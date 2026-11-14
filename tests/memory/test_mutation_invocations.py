"""Durable retry tests at the real encrypted store and transaction boundary."""
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from threading import Event

import pytest

from daecore.memory.canonical.retry_outcomes import (
    RETRY_WINDOW_MS,
    MutationInvocation,
    MutationRetryError,
)
from daecore.memory.store import MemoryStore
from tests._helpers.memory_revisions import reviewed_revisions
from tests._helpers.memory_store import store_config
from tests._helpers.processes import PROCESS_START

pytestmark = pytest.mark.usefixtures('canonical_store_authority')
NOW_MS = 1_800_000_000_000
BODY = 'Use a bounded retry budget because retries can amplify an outage.'
KEY = b'I' * 32


@pytest.fixture
def store(tmp_path, monkeypatch):
    monkeypatch.setattr('time.time_ns', lambda: (NOW_MS) * 1_000_000)
    instance = MemoryStore(store_config(tmp_path), encryption_key=KEY)
    yield instance
    instance.close()


def at(monkeypatch, ms):
    monkeypatch.setattr('time.time_ns', lambda: ms * 1_000_000)


def remember(store, content=BODY, *, agent='claude-code'):
    with MutationInvocation(store, 'remember', {'content': content}, agent=agent) as invocation:
        if invocation.replay is not None:
            return invocation.replay, True, invocation.availability
        result = store.remember(content)
        packet = {'tool': 'remember', 'ok': True, 'outcome': result.disposition.value,
                  'duration_ms': 0.0, 'id': result.record.id}
        invocation.complete(packet, [result.record.id])
        return packet, False, invocation.availability


def census(store, tables=('records', 'events', 'projection_outbox')):
    return tuple(store.database._connection().execute(f'SELECT count(*) FROM {table}').fetchone()[0]
                 for table in tables)


RETRY_LEDGER = ('mutation_invocations', 'mutation_invocation_references')


def orphan_references(store):
    return store.database._connection().execute(
        'SELECT count(*) FROM mutation_invocation_references r WHERE NOT EXISTS '
        '(SELECT 1 FROM mutation_invocations i WHERE i.request_digest = r.request_digest)',
    ).fetchone()[0]


def admitted(function, *args):
    """Run as a separately admitted writer, the way a concurrent request does."""
    from daecore.operations.contract import Authority, Effect
    from daecore.operations.registry import INTERNAL_OPERATION_TYPES
    from daecore.operations.runtime import domain_authority_scope

    with domain_authority_scope(internal_operation_type=INTERNAL_OPERATION_TYPES['canonical-store-mutation'],
                                authority=Authority.CANONICAL_STORE, effect=Effect.MUTATE):
        return function(*args)


def test_lost_response_reopens_original_outcome_without_reaffirmation(store):
    original, replayed, _ = remember(store)
    assert not replayed and original['outcome'] == 'created'
    before = census(store)
    store.close()

    replay, replayed, availability = remember(store)

    assert replayed and availability == 'unchanged' and replay == original
    assert census(store) == before
    other, replayed, _ = remember(store, agent='codex')
    assert not replayed and other['outcome'] == 'reaffirmed'
    assert census(store)[1] == before[1] + 1


def test_a_receipt_records_the_stable_operation_and_replays_the_tools_reply(store):
    """Renaming a tool changes only the tool-to-operation map, never what receipts store."""
    from daecore.memory.canonical.retry_outcomes import TOOL_OPERATIONS

    original, _, _ = remember(store)

    stored = store.database._connection().execute('SELECT operation FROM mutation_invocations').fetchall()
    assert [row[0] for row in stored] == ['memory.remember']
    assert remember(store)[0]['tool'] == original['tool'] == 'remember'
    assert all(operation.startswith('memory.') and operation not in TOOL_OPERATIONS
               for operation in TOOL_OPERATIONS.values())


def test_request_identity_covers_arguments_agent_and_workspace(store):
    remember(store)
    assert not remember(store, 'A different claim is a different request.')[1]
    assert not remember(store, agent='codex')[1]
    with MutationInvocation(store, 'remember', {'content': BODY}, agent='claude-code',
                            workspace_id='ws-other') as elsewhere:
        assert elsewhere.replay is None


def test_interrupted_staged_writes_roll_back_and_the_identical_request_runs_again(store):
    with pytest.raises(KeyboardInterrupt):
        with MutationInvocation(store, 'remember', {'content': BODY}, agent='claude-code'):
            store.remember(BODY)
            store.remember('A second staged record must not leak after an interruption.')
            raise KeyboardInterrupt

    assert census(store) == (0, 0, 0)
    packet, replayed, _ = remember(store)
    assert not replayed and packet['outcome'] == 'created'
    assert census(store) == (1, 1, 1)


def test_preparation_does_not_hold_the_writer_and_staged_rows_are_private(store):
    with MutationInvocation(store, 'remember', {'content': BODY}) as invocation:
        with ThreadPoolExecutor(max_workers=1) as pool:
            unrelated = pool.submit(store.remember, 'Independent work can commit during preparation.').result(timeout=5)
        result = store.remember(BODY)
        assert store.get(result.record.id) is not None
        with ThreadPoolExecutor(max_workers=1) as pool:
            assert pool.submit(store.get, result.record.id).result(timeout=5) is None
            assert pool.submit(store.get, unrelated.record.id).result(timeout=5) is not None
        reader = store.database.projection_worker_database()
        try:
            assert reader.get_record(result.record.id) is None
        finally:
            reader.close()
        invocation.complete({'tool': 'remember', 'ok': True, 'outcome': 'created',
                             'duration_ms': 0.0, 'id': result.record.id}, [result.record.id])
    assert store.get(result.record.id) is not None


def test_rollback_cleanup_requires_an_active_invocation_and_callable(store):
    invocation = MutationInvocation(store, 'remember', {'content': BODY})
    with pytest.raises(RuntimeError, match='active, unfinished'):
        invocation.on_rollback(lambda: None)
    with invocation:
        with pytest.raises(TypeError, match='callable'):
            invocation.on_rollback(None)
    with pytest.raises(RuntimeError, match='active, unfinished'):
        invocation.on_rollback(lambda: None)


@pytest.fixture
def blocked_slot(monkeypatch):
    """Observe a real denied lease attempt before letting its holder finish."""
    from daecore.memory.canonical import retry_outcomes as invocations
    blocked = Event()
    acquire = invocations.acquire_lease

    @contextmanager
    def observed(*args, **kwargs):
        try:
            with acquire(*args, **kwargs):
                yield
        except invocations.LockHeldError:
            blocked.set()
            raise

    monkeypatch.setattr(invocations, 'acquire_lease', observed)
    return blocked


@pytest.mark.parametrize('commit', [True, False], ids=['committed', 'rolled-back'])
def test_waiting_request_replays_a_commit_or_retries_a_rollback(store, blocked_slot, commit):
    with ThreadPoolExecutor(max_workers=1) as pool:
        with MutationInvocation(store, 'remember', {'content': BODY}, agent='claude-code') as running:
            waiting = pool.submit(admitted, remember, store)
            assert blocked_slot.wait(5), 'the second request never reached the held slot'
            assert not waiting.done()
            record = store.remember(BODY).record
            original = {'tool': 'remember', 'ok': True, 'outcome': 'created', 'duration_ms': 0.0, 'id': record.id}
            if commit:
                running.complete(original, [record.id])
        packet, replayed, _ = waiting.result(timeout=5)
    assert replayed is commit
    if commit:
        assert packet == original
    else:
        assert packet['outcome'] == 'created'
        assert store.get(packet['id']).content == BODY
    assert census(store) == (1, 1, 1)


def test_a_slot_still_held_after_the_wait_is_refused_as_retryable(store, monkeypatch):
    monkeypatch.setattr('daecore.memory.canonical.retry_outcomes.RETRY_SLOT_WAIT_SECONDS', 0.2)
    with MutationInvocation(store, 'remember', {'content': BODY}, agent='claude-code'):
        with ThreadPoolExecutor(max_workers=1) as pool:
            attempted = pool.submit(admitted, remember, store)
            with pytest.raises(MutationRetryError) as refused:
                attempted.result(timeout=5)
    assert refused.value.code == 'mutation_in_progress' and refused.value.retryable
    assert census(store) == (0, 0, 0)


@pytest.mark.parametrize('allowance', [0.0, 0.3])
def test_in_a_call_the_wait_lasts_as_long_as_the_call_allows(store, monkeypatch, allowance):
    """The fixed bound applies outside a call; inside one, the wait ends with the
    call's deadline less the reply reserve, at once when nothing is left."""
    from daecore.request_deadline import REPLY_RESERVE, RequestDeadline, bind_deadline

    monkeypatch.setattr('daecore.memory.canonical.retry_outcomes.RETRY_SLOT_WAIT_SECONDS', 0.05)

    def remember_within(allowance):
        with bind_deadline(RequestDeadline(time.perf_counter(), REPLY_RESERVE + allowance)):
            return admitted(remember, store)

    with MutationInvocation(store, 'remember', {'content': BODY}, agent='claude-code'):
        with ThreadPoolExecutor(max_workers=1) as pool:
            started = time.perf_counter()
            with pytest.raises(MutationRetryError) as refused:
                pool.submit(remember_within, allowance).result(timeout=5)
            waited = time.perf_counter() - started
    assert refused.value.code == 'mutation_in_progress'
    assert (waited < 0.25) if allowance == 0.0 else (0.25 <= waited < 1.0), waited


def remember_elsewhere(store):
    """An unrelated request, whose reservation prunes expired bindings."""
    for index in range(8):
        try:
            return remember(store, f'Unrelated constraint {index}: keep audit logs for a year.')
        except MutationRetryError as exc:  # it hashed to the running request's lock
            if exc.code != 'mutation_in_progress':
                raise
    raise AssertionError('every unrelated request shared the running request lock')


@pytest.mark.parametrize('pruned', [False, True])
def test_a_retry_still_running_when_the_hour_ends_commits_nothing(store, monkeypatch, pruned):
    with pytest.raises(KeyboardInterrupt):
        with MutationInvocation(store, 'remember', {'content': BODY}, agent='claude-code'):
            raise KeyboardInterrupt  # the first attempt leaves a binding without an outcome
    at(monkeypatch, NOW_MS + RETRY_WINDOW_MS - 1)
    with pytest.raises(MutationRetryError) as closed:
        with MutationInvocation(store, 'remember', {'content': BODY}, agent='claude-code') as retry:
            assert retry.replay is None
            at(monkeypatch, NOW_MS + RETRY_WINDOW_MS)
            if pruned:
                with ThreadPoolExecutor(max_workers=1) as pool:
                    pool.submit(admitted, remember_elsewhere, store).result(timeout=20)
                assert census(store, RETRY_LEDGER) == (1, 1)  # the retry's binding is gone
            record = store.remember(BODY).record
            retry.complete({'tool': 'remember', 'ok': True, 'outcome': 'created',
                            'duration_ms': 0.0, 'id': record.id}, [record.id])
    assert closed.value.code == 'retry_window_closed' and closed.value.retryable
    unrelated = (1, 1, 1) if pruned else (0, 0, 0)
    assert census(store) == unrelated and orphan_references(store) == 0

    packet, replayed, _ = remember(store)  # the identical call is now a new action

    assert not replayed and packet['outcome'] == 'created'
    assert census(store) == tuple(count + 1 for count in unrelated)
    assert census(store, RETRY_LEDGER) == ((2, 2) if pruned else (1, 1)) and orphan_references(store) == 0


def test_the_window_bounds_recognition_and_pruning_removes_references(store, monkeypatch):
    first, _, _ = remember(store)
    at(monkeypatch, NOW_MS - 5_000)  # a backward clock stays inside the window
    assert remember(store) == (first, True, 'unchanged')
    at(monkeypatch, NOW_MS + RETRY_WINDOW_MS - 1)
    assert remember(store)[1]

    at(monkeypatch, NOW_MS + RETRY_WINDOW_MS)
    again, replayed, _ = remember(store)

    assert not replayed and again['outcome'] == 'reaffirmed'
    assert census(store, RETRY_LEDGER) == (1, 1) and orphan_references(store) == 0
    at(monkeypatch, NOW_MS + 2 * RETRY_WINDOW_MS)
    remember(store, 'A later unrelated write prunes the expired request.')
    assert census(store, RETRY_LEDGER) == (1, 1) and orphan_references(store) == 0


def test_changed_current_state_is_disclosed_without_reapplying_original_write(store):
    original, _, _ = remember(store)
    remember(store, agent='codex')  # a second agent reaffirms the same claim
    before = census(store)
    replay, replayed, availability = remember(store)
    assert replay == original and replayed and availability == 'changed'
    assert census(store) == before


def test_a_reviewed_noop_holds_its_state_until_receipt_then_erasure_redacts_replay(store):
    from daecore.memory.annotation_writes import annotate_record

    record = store.remember(BODY).record
    note = annotate_record(store, record.id, content='The boundary also covers workers.',
        expected_revisions=reviewed_revisions(store, record.id),
    )
    arguments = {'id': record.id, 'content': 'The boundary also covers workers.'}
    ready = Event()

    def erase():
        from daecore.operations.contract import Authority, Effect
        from daecore.operations.registry import INTERNAL_OPERATION_TYPES
        from daecore.operations.runtime import domain_authority_scope

        ready.set()
        with domain_authority_scope(internal_operation_type=INTERNAL_OPERATION_TYPES['canonical-store-mutation'],
                                    authority=Authority.CANONICAL_STORE, effect=Effect.MUTATE), store._locked():
            store.database.commit_erasure({record.id: record.incarnation_id})

    with ThreadPoolExecutor(max_workers=1) as writer:
        with MutationInvocation(store, 'annotate_memory', arguments) as invocation:
            unchanged = annotate_record(store, record.id, content=arguments['content'],
                expected_revisions=reviewed_revisions(store, record.id),
            )
            assert unchanged['outcome'] == 'unchanged' and invocation.started
            future = writer.submit(erase)
            assert ready.wait(timeout=5)
            with pytest.raises(TimeoutError):
                future.result(timeout=0.05)
            invocation.complete({'tool': 'annotate_memory', 'ok': True, 'outcome': 'unchanged', 'duration_ms': 0.0,
                                 'id': record.id, 'note_id': note['note_id']}, [record.id])
            assert invocation.availability == 'unchanged'
        future.result(timeout=5)
    with MutationInvocation(store, 'annotate_memory', arguments) as replay:
        assert replay.availability == 'unavailable' and replay.replay['outcome'] == 'unchanged'
        assert 'id' not in replay.replay and 'note_id' not in replay.replay


def test_erasing_a_neighbor_removes_only_its_id_from_a_saved_result(store):
    neighbors = [store.remember(f'An older memory close to the new one, number {n}.').record for n in (1, 2)]
    with MutationInvocation(store, 'remember', {'content': BODY}, agent='claude-code') as invocation:
        saved = store.remember(BODY).record
        invocation.complete({'tool': 'remember', 'ok': True, 'outcome': 'created', 'duration_ms': 0.0,
                             'id': saved.id, 'neighbors': [record.id for record in neighbors]}, [saved.id])

    def erase(record):
        with store._locked():
            store.database.commit_erasure({record.id: record.incarnation_id})

    # A neighbor is a candidate, not part of the result: the save stays disclosed.
    admitted(erase, neighbors[0])
    replay, replayed, availability = remember(store)
    assert replayed and availability == 'unchanged'
    assert (replay['id'], replay['neighbors']) == (saved.id, [neighbors[1].id])
    admitted(erase, neighbors[1])
    assert 'neighbors' not in remember(store)[0]


def test_non_json_arguments_refuse_before_any_write(store):
    with pytest.raises(MutationRetryError) as refusal:
        MutationInvocation(store, 'remember', {'content': float('nan')})
    assert refusal.value.code == 'invalid_request'
    assert census(store, ('records', 'mutation_invocations')) == (0, 0)


_PROCESS_WRITER = r'''
import os, sys
from pathlib import Path
from types import SimpleNamespace
from daecore.memory.canonical.retry_outcomes import MutationInvocation
from daecore.memory.store import MemoryStore
from daecore.operations.contract import Initiator
from daecore.operations.registry import INTERNAL_OPERATION_TYPES
from daecore.operations.runtime import operation_scope
root, now, mode, body = sys.argv[1:]
import time
time.time_ns = lambda: int(now) * 1_000_000
with operation_scope(INTERNAL_OPERATION_TYPES['canonical-store-mutation'], initiator=Initiator.INTERNAL):
    root = Path(root)
    store = MemoryStore(
        SimpleNamespace(memory_root=root / '.daecore' / 'memory', repo_root=root),
        encryption_key=b'I' * 32,
    )
    with MutationInvocation(store, 'remember', {'content': body}, agent='claude-code') as invocation:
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
        [sys.executable, '-c', PROCESS_START + _PROCESS_WRITER, str(store.repo_root), str(NOW_MS), phase, BODY],
        capture_output=True, text=True, timeout=20, check=False,
    )
    assert process.returncode == 86, process.stderr
    before = census(store)
    if phase == 'before_commit':
        assert before == (0, 0, 0)
    else:
        assert before == (1, 1, 1)
    packet, replayed, _ = remember(store)
    assert replayed is (phase == 'after_commit') and packet['outcome'] == 'created'
    assert census(store) == (1, 1, 1)


def test_identical_request_in_another_process_cannot_execute_twice(store, blocked_slot):
    process = subprocess.Popen(
        [sys.executable, '-c', PROCESS_START + _PROCESS_WRITER, str(store.repo_root), str(NOW_MS), 'hold', BODY],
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
        with ThreadPoolExecutor(max_workers=1) as pool:
            # The identical request waits for the other process's attempt,
            # then replays what it committed instead of writing again.
            competing = pool.submit(admitted, remember, store)
            assert blocked_slot.wait(5), 'the second process never reached the held slot'
            assert not competing.done()
            _, error = process.communicate('complete\n', timeout=15)
            assert process.returncode == 86, error
            packet, replayed, _ = competing.result(timeout=10)
        assert replayed and packet['outcome'] == 'created'
        assert census(store) == (1, 1, 1)
    finally:
        if process.poll() is None:
            process.kill()
            process.communicate(timeout=5)
