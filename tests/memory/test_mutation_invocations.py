"""Durable retry tests at the real encrypted store and transaction boundary."""
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from uuid import UUID

import pytest

from daecore.memory.invocations import MutationInvocation, MutationRetryError
from daecore.memory.store import MemoryStore
from daecore.storage.invocation_schema import RETRY_WINDOW_MS

pytestmark = pytest.mark.usefixtures('canonical_store_authority')
NOW_MS = 1_800_000_000_000
BODY = 'Use a bounded retry budget because retries can amplify an outage.'
KEY = b'I' * 32


def key(tag=1, at=NOW_MS):
    return str(UUID(int=(at << 80) | (7 << 76) | (2 << 62) | tag))


@pytest.fixture
def store(tmp_path, monkeypatch):
    monkeypatch.setattr('time.time_ns', lambda: (NOW_MS) * 1_000_000)
    instance = MemoryStore(tmp_path, encryption_key=KEY)
    yield instance
    instance.close()


def remember(store, request_key, content=BODY):
    with MutationInvocation(store, request_key, 'remember', {'content': content}) as invocation:
        if invocation.replay is not None:
            return invocation.replay, True, invocation.availability
        result = store.remember(content)
        packet = {'tool': 'remember', 'ok': True, 'outcome': result.disposition.value,
                  'duration_ms': 0.0, 'id': result.record.id}
        invocation.complete(packet, [result.record.id])
        return packet, False, invocation.availability


def census(store):
    return tuple(store.backend._connection().execute(f'SELECT count(*) FROM {table}').fetchone()[0]
                 for table in ('records', 'events', 'projection_outbox'))


def test_lost_response_reopens_original_outcome_without_reaffirmation(store):
    original, replayed, _ = remember(store, key())
    assert not replayed and original['outcome'] == 'created'
    before = census(store)
    store.close()

    replay, replayed, availability = remember(store, key())

    assert replayed and availability == 'unchanged' and replay == original
    assert census(store) == before
    deliberate, replayed, _ = remember(store, key(2))
    assert not replayed and deliberate['outcome'] == 'reaffirmed'
    assert census(store)[1] == before[1] + 1


def test_interrupted_staged_writes_roll_back_but_preserve_request_binding(store):
    with pytest.raises(KeyboardInterrupt):
        with MutationInvocation(store, key(), 'remember', {'content': BODY}):
            store.remember(BODY)
            store.remember('A second staged record must not leak after an interruption.')
            raise KeyboardInterrupt

    assert census(store) == (0, 0, 0)
    with pytest.raises(MutationRetryError, match='different request'):
        remember(store, key(), 'A changed request must not steal the pending key.')
    packet, replayed, _ = remember(store, key())
    assert not replayed and packet['outcome'] == 'created'
    assert census(store) == (1, 1, 1)


def test_preparation_does_not_hold_the_writer_and_staged_rows_are_private(store):
    with MutationInvocation(store, key(), 'remember', {'content': BODY}) as invocation:
        with ThreadPoolExecutor(max_workers=1) as pool:
            unrelated = pool.submit(store.remember, 'Independent work can commit during preparation.').result(timeout=5)
        result = store.remember(BODY)
        assert store.get(result.record.id) is not None
        with ThreadPoolExecutor(max_workers=1) as pool:
            assert pool.submit(store.get, result.record.id).result(timeout=5) is None
            assert pool.submit(store.get, unrelated.record.id).result(timeout=5) is not None
        reader = store.backend.projection_worker_backend()
        try:
            assert reader.get_record(result.record.id) is None
        finally:
            reader.close()
        invocation.complete({'tool': 'remember', 'ok': True, 'outcome': 'created',
                             'duration_ms': 0.0, 'id': result.record.id}, [result.record.id])
    assert store.get(result.record.id) is not None


def test_same_key_concurrency_has_one_executor(store):
    from daecore.operations.contract import Authority, Effect
    from daecore.operations.registry import INTERNAL_OPERATION_TYPES
    from daecore.operations.runtime import domain_authority_scope

    def attempt():
        with domain_authority_scope(internal_operation_type=INTERNAL_OPERATION_TYPES['canonical-store-mutation'],
                                    authority=Authority.CANONICAL_STORE, effect=Effect.MUTATE):
            return remember(store, key())

    with MutationInvocation(store, key(), 'remember', {'content': BODY}):
        with ThreadPoolExecutor(max_workers=1) as pool:
            attempted = pool.submit(attempt)
            with pytest.raises(MutationRetryError) as refused:
                attempted.result(timeout=5)
    assert refused.value.code == 'mutation_in_progress' and refused.value.retryable
    assert census(store) == (0, 0, 0)


def test_expired_pruned_key_and_clock_reversal_cannot_reexecute(store, monkeypatch):
    remember(store, key())
    before = census(store)
    monkeypatch.setattr('time.time_ns', lambda: (NOW_MS + RETRY_WINDOW_MS) * 1_000_000)
    with pytest.raises(MutationRetryError) as expired:
        remember(store, key())
    assert expired.value.code == 'idempotency_key_expired'
    assert store.backend._connection().execute('SELECT count(*) FROM mutation_invocations').fetchone()[0] == 0
    monkeypatch.setattr('time.time_ns', lambda: (NOW_MS + 1) * 1_000_000)
    with pytest.raises(MutationRetryError) as regressed:
        remember(store, key())
    assert regressed.value.code == 'mutation_clock_regressed'
    monkeypatch.setattr('time.time_ns', lambda: (NOW_MS + RETRY_WINDOW_MS + 1) * 1_000_000)
    with pytest.raises(MutationRetryError) as pruned:
        remember(store, key())
    assert pruned.value.code == 'idempotency_key_expired'
    assert census(store) == before


def test_changed_current_state_is_disclosed_without_reapplying_original_write(store):
    original, _, _ = remember(store, key())
    remember(store, key(2))
    before = census(store)
    replay, replayed, availability = remember(store, key())
    assert replay == original and replayed and availability == 'changed'
    assert census(store) == before


@pytest.mark.parametrize('staged', [False, True])
def test_expiry_during_execution_refuses_and_preserves_the_clock_fence(store, monkeypatch, staged):
    with pytest.raises(MutationRetryError) as expired:
        with MutationInvocation(store, key(), 'remember', {'content': BODY}) as invocation:
            if staged:
                record = store.remember(BODY).record
            monkeypatch.setattr('time.time_ns', lambda: (NOW_MS + RETRY_WINDOW_MS) * 1_000_000)
            if staged:
                invocation.complete({'tool': 'remember', 'ok': True, 'outcome': 'created',
                                     'duration_ms': 0.0, 'id': record.id}, [record.id])
            else:
                store.remember(BODY)
    assert expired.value.code == 'idempotency_key_expired'
    assert census(store) == (0, 0, 0)
    monkeypatch.setattr('time.time_ns', lambda: (NOW_MS) * 1_000_000)
    with pytest.raises(MutationRetryError) as rewind:
        remember(store, key())
    assert rewind.value.code == 'mutation_clock_regressed'


def test_replacement_invalidates_old_keys_even_when_the_result_ledger_was_rolled_back(store, monkeypatch):
    remember(store, key())
    predecessor = store.backend.mutation_retry_watermark()
    with store._locked():
        # This is the boundary an already-verified restore invokes. The
        # predecessor can be newer than the restored database or current clock.
        boundary = store.backend.invalidate_mutation_retries(previous_checked_ms=predecessor + 100)
    assert boundary == NOW_MS + 100
    assert store.backend._connection().execute('SELECT count(*) FROM mutation_invocations').fetchone()[0] == 0
    monkeypatch.setattr('time.time_ns', lambda: (boundary + 1) * 1_000_000)
    with pytest.raises(MutationRetryError) as old:
        remember(store, key())
    assert old.value.code == 'idempotency_key_invalidated'
    _, replayed, _ = remember(store, key(2, at=boundary + 1))
    assert not replayed


def test_erasure_between_a_successful_noop_and_its_result_commit_wins_disclosure(store):
    from daecore.memory.correction import annotate_record

    record = store.remember(BODY).record
    note = annotate_record(store, record.id, content='The boundary also covers workers.')
    arguments = {'target_memory_id': record.id, 'content': 'The boundary also covers workers.'}
    with MutationInvocation(store, key(), 'annotate_memory', arguments) as invocation:
        unchanged = annotate_record(store, record.id, content=arguments['content'])
        assert unchanged['outcome'] == 'unchanged'
        assert not invocation.started
        # Simulate a different admitted writer without inheriting this call's
        # private connection. A result-only no-op has not retained the lock.
        def erase():
            from daecore.operations.contract import Authority, Effect
            from daecore.operations.registry import INTERNAL_OPERATION_TYPES
            from daecore.operations.runtime import domain_authority_scope

            with domain_authority_scope(internal_operation_type=INTERNAL_OPERATION_TYPES['canonical-store-mutation'],
                                        authority=Authority.CANONICAL_STORE, effect=Effect.MUTATE), store._locked():
                store.backend.commit_erasure({record.id: record.incarnation_id})
        with ThreadPoolExecutor(max_workers=1) as writer:
            writer.submit(erase).result(timeout=5)
        invocation.complete({'tool': 'annotate_memory', 'ok': True, 'outcome': 'unchanged', 'duration_ms': 0.0,
                             'id': record.id, 'annotation_event_id': note['annotation_event_id']}, [record.id])
        assert invocation.availability == 'unavailable'
    with MutationInvocation(store, key(), 'annotate_memory', arguments) as replay:
        assert replay.availability == 'unavailable' and replay.replay['outcome'] == 'unchanged'
        assert 'id' not in replay.replay and 'annotation_event_id' not in replay.replay


@pytest.mark.parametrize(('request_key', 'code'), [
    ('00000000-0000-4000-8000-000000000000', 'invalid_idempotency_key'),
    ('not-a-key', 'invalid_idempotency_key'),
    (key(at=NOW_MS + 1), 'idempotency_key_in_future'),
])
def test_invalid_and_future_keys_never_mutate(store, request_key, code):
    with pytest.raises(MutationRetryError) as refusal:
        remember(store, request_key)
    assert refusal.value.code == code
    assert census(store) == (0, 0, 0)


_PROCESS_WRITER = r'''
import json, os, sys
from daecore.memory import invocations
from daecore.memory.invocations import MutationInvocation
from daecore.memory.store import MemoryStore
from daecore.operations.contract import Initiator
from daecore.operations.registry import INTERNAL_OPERATION_TYPES
from daecore.operations.runtime import operation_scope
root, request_key, now, mode, body = sys.argv[1:]
import time
time.time_ns = lambda: int(now) * 1_000_000
with operation_scope(INTERNAL_OPERATION_TYPES['canonical-store-mutation'], initiator=Initiator.INTERNAL):
    store = MemoryStore(root, encryption_key=b'I' * 32)
    with MutationInvocation(store, request_key, 'remember', {'content': body}) as invocation:
        if mode == 'hold':
            print('reserved', flush=True)
            assert sys.stdin.readline().strip() == 'complete'
        result = store.remember(body)
        if mode == 'before_commit':
            os._exit(86)
        packet = {'tool': 'remember', 'ok': True, 'outcome': result.disposition.value,
                  'duration_ms': 0.0, 'id': result.record.id}
        invocation.complete(packet, [result.record.id])
        os._exit(86)
'''


@pytest.mark.parametrize('phase', ['before_commit', 'after_commit'])
def test_abrupt_process_exit_preserves_one_atomic_outcome(store, phase):
    process = subprocess.run(
        [sys.executable, '-c', _PROCESS_WRITER, str(store.repo_root), key(), str(NOW_MS), phase, BODY],
        capture_output=True, text=True, timeout=20, check=False,
    )
    assert process.returncode == 86, process.stderr
    before = census(store)
    if phase == 'before_commit':
        assert before == (0, 0, 0)
    else:
        assert before == (1, 1, 1)
    packet, replayed, _ = remember(store, key())
    assert replayed is (phase == 'after_commit') and packet['outcome'] == 'created'
    assert census(store) == (1, 1, 1)


def test_same_key_in_another_process_cannot_execute_twice(store):
    process = subprocess.Popen(
        [sys.executable, '-c', _PROCESS_WRITER, str(store.repo_root), key(), str(NOW_MS), 'hold', BODY],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0),
    )
    try:
        with ThreadPoolExecutor(max_workers=1) as reader:
            ready = reader.submit(process.stdout.readline)
            try:
                assert ready.result(timeout=15).strip() == 'reserved'
            except BaseException:
                process.kill()
                raise
        with pytest.raises(MutationRetryError) as competing:
            remember(store, key())
        assert competing.value.code == 'mutation_in_progress'
        _, error = process.communicate('complete\n', timeout=15)
        assert process.returncode == 86, error
        packet, replayed, _ = remember(store, key())
        assert replayed and packet['outcome'] == 'created'
        assert census(store) == (1, 1, 1)
    finally:
        if process.poll() is None:
            process.kill()
            process.communicate(timeout=5)
