"""Similarity suggests an investigation; only exact identity reaffirms memory."""
from contextlib import closing, contextmanager
from datetime import timedelta

import pytest

from daecore.memory.correction import supersede_record
from daecore.memory.correction_request import CorrectionRequest
from daecore.memory.records.authorship import MemoryAuthor
from daecore.memory.records.contracts import memory_id
from daecore.memory.records.remember import RememberDisposition
from daecore.memory.store import MemoryStore
from daecore.time_utils import utc_now
from tests._helpers.evidence_ids import imp_ref
from tests._helpers.memory_revisions import reviewed_revisions
from tests._helpers.memory_state import set_exact_record_state
from tests._helpers.memory_store import store_config

pytestmark = pytest.mark.usefixtures('canonical_store_authority')


@pytest.fixture
def store(tmp_path):
    with closing(MemoryStore(store_config(tmp_path))) as value:
        yield value


def test_a_hint_saves_distinct_text_without_changing_its_match(store):
    first = store.remember('Retain requests for seven days.', author=MemoryAuthor(workspace_id='ws-first')).record
    before = first.to_dict()
    events_before = [event for event in store.list_events() if event.record_id == first.id]
    store.configure_similar_memory_probe(threshold=0.94, probe=lambda text: [(first.id, 0.99)])

    result = store.remember('Retain requests for fourteen days.', author=MemoryAuthor(workspace_id='ws-second'))

    assert result.disposition is RememberDisposition.CREATED
    assert result.record.content == 'Retain requests for fourteen days.'
    assert result.record.id != first.id
    assert result.similar_memory_id == first.id
    assert result.workspace_id == 'ws-second'
    assert store.get(first.id).to_dict() == before
    assert [event for event in store.list_events() if event.record_id == first.id] == events_before
    assert len(store.list_records()) == 2
    repeated = store.remember(result.record.content)
    assert repeated.disposition is RememberDisposition.REAFFIRMED
    assert repeated.similar_memory_id is None
    assert len(store.list_records()) == 2


def test_a_pending_winner_never_pays_for_a_similarity_probe(store):
    target = store.remember('The wording a correction will replace.').record
    asked = []
    store.configure_similar_memory_probe(threshold=0.94, probe=lambda text: asked.append(text) or [])

    store.remember('The replacement wording.', _pending_winner_for=target.id)

    assert asked == []


@pytest.mark.parametrize('score,expected', [(0.939, False), (0.94, True), (1.0, True)])
def test_hint_threshold_controls_only_the_suggestion(store, score, expected):
    first = store.remember('First exact body.').record
    store.configure_similar_memory_probe(threshold=0.94, probe=lambda text: [(first.id, score)])
    result = store.remember('Second exact body.')
    assert result.record.id == memory_id('Second exact body.')
    assert result.similar_memory_id == (first.id if expected else None)


@pytest.mark.parametrize('hit,warning', [
    (None, False),
    ((None, 1.0), False),
    (('not-an-id', 1.0), True),
    ((imp_ref('source'), 1.0), True),
    ((memory_id('absent'), 1.0), False),
    ((memory_id('absent'), float('nan')), True),
    ((memory_id('absent'), float('inf')), True),
    ((memory_id('absent'), 1.01), True),
    ((memory_id('absent'), True), True),
    ((memory_id('absent'), 'invalid'), True),
    (('wrong',), True),
])
def test_absent_or_invalid_probe_never_blocks_or_redirects_a_write(store, hit, warning):
    store.configure_similar_memory_probe(threshold=0.94, probe=lambda text: None if hit is None else [hit])
    result = store.remember('Distinct evidence must be durable.')
    assert result.disposition is RememberDisposition.CREATED
    assert result.record.id == memory_id('Distinct evidence must be durable.')
    assert result.similar_memory_id is None
    assert result.warnings == (('similar_memory_probe_unavailable',) if warning else ())


@pytest.mark.parametrize('probe', [None, lambda text: (_ for _ in ()).throw(RuntimeError('offline'))])
def test_unavailable_probe_discloses_missing_hint_after_saving(store, probe, caplog):
    store.configure_similar_memory_probe(threshold=0.94, probe=probe)
    with caplog.at_level('WARNING', logger='daecore.memory.writes'):
        result = store.remember('Save even when the hint is unavailable.')
    assert result.record.id == memory_id(result.record.content)
    assert result.warnings == ('similar_memory_probe_unavailable',)
    assert result.similar_memory_id is None
    # A failed probe logs its exception's class and message as the cause.
    logged = [record.getMessage() for record in caplog.records if record.name == 'daecore.memory.writes']
    assert logged == ([] if probe is None else ['similar-memory hint skipped (RuntimeError: offline)'])


def test_exact_repeat_skips_similarity_and_keeps_provenance(store):
    first = store.remember('An exact repeat.', author=MemoryAuthor(workspace_id='ws-first')).record

    def probe(text):
        pytest.fail('an exact repeat ran similarity inference')

    store.configure_similar_memory_probe(threshold=0.94, probe=probe)
    repeated = store.remember(first.content, author=MemoryAuthor(workspace_id='ws-second'))
    assert repeated.disposition is RememberDisposition.REAFFIRMED
    assert repeated.record.id == first.id
    assert repeated.workspace_id == 'ws-first'
    assert repeated.record.metadata['corroboration_origins'] == ['ws-first', 'ws-second']
    again = store.remember(first.content, author=MemoryAuthor(workspace_id='ws-second')).record
    assert again.metadata['corroboration_origins'] == ['ws-first', 'ws-second']
    assert repeated.similar_memory_id is None


def test_dormant_match_is_suggested_without_reaffirming_it(store):
    first = store.remember('A dormant current assertion.').record
    first.dormant_at = utc_now() - timedelta(days=1)
    set_exact_record_state(store, [first])
    before = store.get(first.id).to_dict()
    store.configure_similar_memory_probe(threshold=0.94, probe=lambda text: [(first.id, 1.0)])
    result = store.remember('A different current assertion.')
    assert result.similar_memory_id == first.id
    assert store.get(first.id).to_dict() == before
    assert result.record.id != first.id


def test_match_retired_during_probe_is_not_suggested(store):
    first = store.remember('A candidate which will retire.').record

    def probe(text):
        supersede_record(store, first.id, CorrectionRequest(
            reason='The assertion was withdrawn.', expected_revisions=reviewed_revisions(store, first.id),
        ),
        )
        return [(first.id, 1.0)]

    store.configure_similar_memory_probe(threshold=0.94, probe=probe)
    result = store.remember('New evidence after retirement.')
    assert result.similar_memory_id is None
    assert result.record.is_current
    assert not store.get(first.id).is_current


def test_held_candidate_is_not_exposed_or_changed(store):
    from daecore.memory.canonical.record_holds import PayloadFailure, create_hold, runtime_identity

    first = store.remember('Evidence withheld for a validation issue.').record
    connection = store.database._connection()
    raw = connection.execute('SELECT payload FROM records WHERE id=?', (first.id,)).fetchone()[0]
    assert create_hold(
        connection, record_id=first.id, raw_payload=raw,
        failure=PayloadFailure('test_validation_failure', first.schema_version),
        current_runtime_identity=runtime_identity(),
    )
    connection.commit()
    store.configure_similar_memory_probe(threshold=0.94, probe=lambda text: [(first.id, 1.0)])

    result = store.remember('Independent evidence can still be saved.')

    assert result.disposition is RememberDisposition.CREATED
    assert result.similar_memory_id is None
    assert store.get(first.id) is None
    assert connection.execute('SELECT payload FROM records WHERE id=?', (first.id,)).fetchone()[0] == raw


def test_probe_stays_outside_writer_lock_and_uses_indexed_record_reads(store, monkeypatch):
    first = store.remember('Prior evidence.').record
    held = False
    original_lock = store._locked

    @contextmanager
    def observed_lock():
        nonlocal held
        assert not held
        held = True
        try:
            with original_lock():
                yield
        finally:
            held = False

    def probe(text):
        assert not held
        return [(first.id, 1.0)]

    monkeypatch.setattr(store, '_locked', observed_lock)
    monkeypatch.setattr(store.database, 'read_records', lambda: pytest.fail('remember scanned all records'))
    store.configure_similar_memory_probe(threshold=0.94, probe=probe)
    result = store.remember('New evidence.')
    assert result.record.id == memory_id('New evidence.')
    assert result.similar_memory_id == first.id


def test_concurrent_exact_write_is_reaffirmed_and_keeps_probe_warning(store):
    def probe(content):
        # The competing exact write does not recurse into this observer.
        store._writer._similar_memory_probe = None
        store.remember(content)
        raise RuntimeError('probe failed after the other write')

    store.configure_similar_memory_probe(threshold=0.94, probe=probe)
    result = store.remember('The concurrent exact body.')
    assert result.disposition is RememberDisposition.REAFFIRMED
    assert result.warnings == ('similar_memory_probe_unavailable',)
    assert result.similar_memory_id is None
    assert len(store.list_records()) == 1


def test_a_new_memory_lists_its_closest_current_neighbors_nearest_first(store):
    near, retired, far, middle, extra, faint = (store.remember(text).record for text in (
        'Near neighbor.', 'A neighbor that will retire.', 'Farther neighbor.', 'Middle neighbor.',
        'One more neighbor.', 'A faint neighbor.'))
    supersede_record(store, retired.id, CorrectionRequest(reason='Withdrawn.', expected_revisions=reviewed_revisions(store, retired.id)))
    store.configure_similar_memory_probe(threshold=0.94, probe=lambda text: [
        (near.id, 0.96), (retired.id, 0.9), (far.id, 0.6), (middle.id, 0.55), (extra.id, 0.5), (faint.id, 0.39)])

    result = store.remember('The new claim.')

    assert [observed.record.id for observed in result.neighbors] == [near.id, far.id, middle.id]
    assert result.similar_memory_id == near.id
    assert store.remember('The new claim.').neighbors == (), 'an exact repeat compares nothing'


def test_unconfigured_store_saves_without_a_hint_or_warning(store):
    store.remember('Existing text.')
    result = store.remember('Different text.', author=MemoryAuthor(workspace_id=None))
    assert result.disposition is RememberDisposition.CREATED
    assert result.similar_memory_id is None and result.warnings == ()
    assert result.workspace_id is None
def test_similarity_deadline_cannot_insert_with_a_skipped_check(store):
    import time

    from daecore.inference.execution import inference_request, inference_wait, wait_for_availability
    from daecore.request_deadline import RequestDeadline, RequestDeadlineExceeded, bind_deadline

    def probe(_content):
        with inference_wait('required'):
            wait_for_availability(lambda **_kw: True, provider='CPUExecutionProvider', operation='similarity')
        pytest.fail('expired similarity ran')

    store.configure_similar_memory_probe(threshold=.9, probe=probe)
    deadline = RequestDeadline(time.perf_counter() - 1, .5)
    before = store.list_records()
    with bind_deadline(deadline), inference_request(deadline=deadline.deadline), pytest.raises(RequestDeadlineExceeded):
        store.remember('A new memory must retain its required duplicate check.')
    assert store.list_records() == before
