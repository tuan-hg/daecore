"""An undo here must not block a later import from a device that still holds the undone change."""
from contextlib import closing

import pytest

from daecore.config import load_config
from daecore.memory.correction import revert_correction, supersede_record
from daecore.memory.correction_request import CorrectionRequest, Replacement
from daecore.memory.records.citation_inputs import CitationInput
from daecore.memory.records.correction_history.contracts import CorrectionHistoryError
from daecore.memory.store import MemoryStore
from tests._helpers.memory_revisions import reviewed_revisions
from tests.transfer._harness import canonical_mutation
from tests.transfer.test_repeated_transfers import devices, records, send

pytestmark = pytest.mark.usefixtures('canonical_store_authority')


def _correct(device, target, *, text=None, winner=None, reason='a change', cites=None):
    """Correct one memory to new text, to a memory already saved, or to nothing."""
    with device.as_source(), closing(MemoryStore(load_config())) as store, canonical_mutation():
        record = store.remember(text).record if text else store.get(winner) if winner else None
        change = supersede_record(
            store, target,
            CorrectionRequest(reason=reason, citations=(CitationInput(cites),) if cites else (),
                              expected_revisions=reviewed_revisions(store, target, winner=record, winner_created=bool(text))),
            replacement=Replacement(record, created=bool(text), activate=bool(text)) if record else None,
        )
        return record.id if record else None, change['correction_id']


def _undo(device, correction):
    with device.as_source(), closing(MemoryStore(load_config())) as store, canonical_mutation():
        revert_correction(store, correction)


def _erase(device, identity):
    device.seal_source_erasure(identity, records(device)[identity].incarnation_id)
    device.converge_source_erasure()


def _sent_then_undone(tmp_path, *, copies=1):
    """The laptop keeps a change the desktop sent it, and the desktop has since undone that change."""
    desktop, laptop = devices(tmp_path)
    shared = desktop.remember_on_source('Release on Monday.')
    send(desktop, new=1, existing=0)
    changed, correction = _correct(desktop, shared, text='Release on Tuesday.')
    for copy in range(copies):
        send(desktop, new=int(not copy), existing=1 + copy)
    _undo(desktop, correction)
    assert changed not in records(desktop) and records(desktop)[shared].is_current
    return desktop, laptop, shared, changed


def _import_on_desktop(laptop, **export_options):
    """Import a fresh export from the laptop; also says whether the preview was reached."""
    previews = []
    exported, code = laptop.export(**export_options)
    assert exported.ok, exported.detail
    outcome = laptop.import_file(exported.path, code, approve=lambda preview: previews.append(preview) or True)
    return outcome, previews


@pytest.mark.parametrize('case', ['unchanged', 'received twice', 'original erased there', 'named in a document here'])
def test_new_work_arrives_while_the_undone_change_stays_out(tmp_path, case):
    desktop, laptop, shared, changed = _sent_then_undone(tmp_path, copies=2 if case == 'received twice' else 1)
    if case == 'original erased there':
        _erase(laptop, shared)
    if case == 'named in a document here':
        guide = laptop.workspace / 'docs' / 'guide.md'
        assert guide.exists()
        guide.write_text(f'# Releases\n\nWe undid {changed}.\n', encoding='utf-8')
    kept = records(desktop)[shared]
    new = laptop.remember_on_source('The office closes at six.')

    outcome, (preview,) = _import_on_desktop(laptop)

    assert outcome.ok and outcome.verified, outcome.to_dict()
    assert (outcome.counts['records'], outcome.erasure_withheld, preview.withheld_records) == (1, 1, 1)
    assert set(records(desktop)) == {shared, new}
    assert records(desktop)[shared] == kept
    # The undo keeps holding for the next export too.
    later = laptop.remember_on_source('The office opens at eight.')
    outcome, _ = _import_on_desktop(laptop)
    assert outcome.ok and set(records(desktop)) == {shared, new, later}


def test_an_undone_change_that_cited_evidence_stays_out_too(tmp_path):
    """The change's own citation travels with its memory even when the correction does not."""
    desktop, laptop = devices(tmp_path)
    shared = desktop.remember_on_source('Release on Monday.')
    evidence = desktop.remember_on_source('The team moved the release.')
    send(desktop, new=2, existing=0)
    changed, correction = _correct(desktop, shared, text='Release on Tuesday.', cites=evidence)
    send(desktop, new=1, existing=2)
    assert records(laptop)[changed].citations
    _undo(desktop, correction)
    new = laptop.remember_on_source('The office closes at six.')

    outcome, _ = _import_on_desktop(laptop)

    assert outcome.ok and outcome.verified, outcome.to_dict()
    assert set(records(desktop)) == {shared, evidence, new}


def test_importing_the_same_file_again_adds_nothing(tmp_path):
    desktop, laptop, shared, _changed = _sent_then_undone(tmp_path)
    new = laptop.remember_on_source('The office closes at six.')
    exported, code = laptop.export()
    assert laptop.import_file(exported.path, code).ok
    before = desktop.store_sha256(desktop.source)

    again = laptop.import_file(exported.path, code)

    assert again.ok and again.verified and again.counts['records'] == 0, again.to_dict()
    assert desktop.store_sha256(desktop.source) == before and set(records(desktop)) == {shared, new}


def test_two_changes_undone_in_a_row_both_stay_out(tmp_path):
    desktop, laptop = devices(tmp_path)
    shared = desktop.remember_on_source('Release on Monday.')
    send(desktop, new=1, existing=0)
    second, first_change = _correct(desktop, shared, text='Release on Tuesday.')
    send(desktop, new=1, existing=1)
    third, second_change = _correct(desktop, second, text='Release on Wednesday.')
    send(desktop, new=1, existing=2)
    _undo(desktop, second_change)
    _undo(desktop, first_change)
    assert {second, third} <= set(records(laptop))
    new = laptop.remember_on_source('The office closes at six.')

    outcome, _ = _import_on_desktop(laptop)

    assert outcome.ok and outcome.erasure_withheld == 2, outcome.to_dict()
    assert set(records(desktop)) == {shared, new} and records(desktop)[shared].is_current


def test_saving_the_undone_words_again_here_keeps_that_new_memory(tmp_path):
    desktop, laptop, shared, changed = _sent_then_undone(tmp_path)
    assert desktop.remember_on_source('Release on Tuesday.') == changed
    kept = records(desktop)[changed]
    new = laptop.remember_on_source('The office closes at six.')

    outcome, _ = _import_on_desktop(laptop)

    assert outcome.ok and outcome.verified, outcome.to_dict()
    assert set(records(desktop)) == {shared, changed, new} and records(desktop)[changed] == kept


@pytest.mark.parametrize('original_erased', [False, True])
def test_a_device_that_received_the_whole_correction_must_still_hold_all_of_it(tmp_path, original_erased):
    desktop, laptop = devices(tmp_path)
    shared = desktop.remember_on_source('Release on Monday.')
    changed, correction = _correct(desktop, shared, text='Release on Tuesday.')
    send(desktop, new=2, existing=0)
    _undo(desktop, correction)
    if original_erased:
        _erase(laptop, shared)
    new = laptop.remember_on_source('The office closes at six.')

    outcome, previews = _import_on_desktop(laptop)

    if original_erased:
        # The laptop kept the correction but not what it replaced, so the undo cannot be proven there.
        assert (outcome.refusal_code, previews) == ('sealed_undo_conflict', []), outcome.to_dict()
        assert set(records(desktop)) == {shared}
        return
    assert outcome.ok and outcome.verified, outcome.to_dict()
    assert set(records(desktop)) == {shared, new} and records(desktop)[shared].is_current


def _cite(laptop, _shared, changed):
    laptop.remember_on_source('Ship early.', citations=(CitationInput(changed),))


def _correct_unrelated_naming(laptop, _shared, changed):
    other = laptop.remember_on_source('The build is slow.')
    _correct(laptop, other, text='The build is fast.', reason=f'It follows {changed}.')


@pytest.mark.parametrize('work', [
    pytest.param(_cite, id='cited'),
    pytest.param(_correct_unrelated_naming, id='named in a reason'),
    pytest.param(lambda laptop, _shared, changed: laptop.remember_on_source(f'As {changed} says, ship early.'), id='named in text'),
    pytest.param(lambda laptop, _shared, changed: laptop.annotate_source_record(changed, 'Only in summer.'), id='noted'),
    pytest.param(lambda laptop, _shared, _changed: laptop.remember_on_source('Release on Tuesday.'), id='saved again'),
    pytest.param(lambda laptop, shared, changed: _correct(laptop, shared, winner=changed), id='adopted'),
    pytest.param(lambda laptop, _shared, changed: _correct(laptop, changed, text='Release on Wednesday.'), id='edited again'),
    pytest.param(lambda laptop, _shared, changed: _correct(laptop, changed), id='retired'),
])
def test_work_that_relies_on_the_undone_change_refuses_before_approval(tmp_path, work):
    desktop, laptop, _shared, changed = _sent_then_undone(tmp_path)
    work(laptop, _shared, changed)
    new = laptop.remember_on_source('The office closes at six.')
    before = desktop.store_sha256(desktop.source)

    outcome, previews = _import_on_desktop(laptop)

    assert (outcome.ok, outcome.refusal_code, previews) == (False, 'sealed_undo_conflict', []), outcome.to_dict()
    # Name the memory, so a person can find it on the other device.
    assert changed[:20] in outcome.detail and 'No memories were added' in outcome.detail
    assert desktop.store_sha256(desktop.source) == before

    # The way out the refusal names: forget that memory on the other device, then export again.
    assert f'daecore forget {changed[:20]}' in outcome.detail
    laptop.schedule_source_forget(changed)
    outcome, _ = _import_on_desktop(laptop, approve_forget=lambda _request: True)
    assert outcome.ok and outcome.verified, outcome.to_dict()
    assert new in records(desktop) and changed not in records(desktop)


def test_only_a_received_copy_may_lack_the_undone_correction(tmp_path):
    """A checkpoint of this device always holds its own corrections, so a gap there is damage."""
    from daecore.memory.canonical.erasure_ledger import ErasureAuthority
    from daecore.memory.exclusion_recovery import converge_exclusions

    desktop, laptop, _shared, _changed = _sent_then_undone(tmp_path)
    with desktop.as_source(), ErasureAuthority.open(desktop.source, key_config=load_config(), read_only=True) as authority:
        exclusions = authority.exclusions()
    with laptop.as_source(), closing(MemoryStore(load_config())) as store, canonical_mutation():
        with pytest.raises(CorrectionHistoryError, match='no retained target events'):
            converge_exclusions(store, exclusions, source_references=lambda _id: set(), deadline=None, admit=lambda _state: 0)
