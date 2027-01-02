"""Recognize a repeated memory change for one hour, and commit each change together with its outcome."""
from __future__ import annotations

import hashlib
import hmac
import secrets
import time
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from copy import deepcopy

from daecore._exclusive_lock import LockHeldError, acquire_lease
from daecore.memory.canonical import _retry_receipts as receipts
from daecore.memory.canonical.errors import CancellationRecoveryPending, MemoryStoreLockError
from daecore.memory.canonical.reference_cleanup import (
    durable_event_references,
    durable_record_references,
)
from daecore.memory.canonical.retry_outcome_schema import (
    MUTATION_TOOLS,
    TOOL_OPERATIONS,
    canonical_json,
)
from daecore.memory.canonical.retry_outcome_schema import (
    RETRY_WINDOW_MS as RETRY_WINDOW_MS,
)
from daecore.operations.context import require_operation_authority
from daecore.operations.contract import Authority, Effect
from daecore.relay_support.protocol import RUNS_AGAIN_ARGUMENT, RUNS_AGAIN_TOOL
from daecore.request_deadline import note_saving

_ACTIVE: ContextVar[MutationInvocation | None] = ContextVar('memory_mutation_invocation', default=None)
_LEASE_STRIPES = 64
RETRY_SLOT_WAIT_SECONDS = 5.0
"""The longest a request outside a tool call waits for another holder of its retry slot."""
_WAIT_POLL_SECONDS = 0.05


class MutationRetryError(ValueError):
    def __init__(self, code: str, message: str, *, retryable: bool = False, field: str | None = None):
        super().__init__(message)
        self.code, self.retryable, self.field = code, retryable, field


def _slot_wait_seconds() -> float:
    """How long this request may wait for its retry slot: in a tool call, as
    long as the call allows; an identical holder's result is then replayed."""
    from daecore.request_deadline import wait_allowance

    allowance = wait_allowance()
    return RETRY_SLOT_WAIT_SECONDS if allowance is None else allowance


def _enter_slot(resources: ExitStack, path) -> None:
    """Hold the retry slot's lease in ``resources``, waiting a bounded time for
    its holder; an identical request's holder commits or rolls back first."""
    deadline = time.monotonic() + _slot_wait_seconds()
    while True:
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            resources.enter_context(acquire_lease(path, exclusive=True))
            return
        except LockHeldError as exc:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise MutationRetryError(
                    'mutation_in_progress',
                    'A mutation holds this bounded retry slot. Retry the identical call later.',
                    retryable=True,
                ) from exc
        except OSError as exc:
            # The slot is taken before the mutation starts, so a slot that cannot
            # be prepared or leased admits nothing; it is a fault, never a held slot.
            raise MemoryStoreLockError.from_fault('the mutation retry slot could not be leased', exc) from exc
        time.sleep(min(_WAIT_POLL_SECONDS, remaining))


def current_invocation(database=None):
    invocation = _ACTIVE.get()
    return invocation if invocation is not None and (database is None or invocation.database is database) else None


class _MutationWrite:
    """One writer view, with changes declared before their rows are inserted."""

    def __init__(self, connection, invocation):
        self.connection = connection
        self.invocation = invocation
        self._changes = None

    def set_changes(self, records, events, *, authored_here=True):
        if self._changes is not None:
            raise RuntimeError('one mutation batch declares its changes once')
        if authored_here and self.invocation is not None:
            self.invocation.attribute_events(events)
        self._changes = records, events

    def finish(self):
        if self._changes is None:
            raise RuntimeError('a mutation writer must declare its changed records and events')
        if self.invocation is not None:
            self.invocation.bind_changes(*self._changes)


@contextmanager
def mutation_writer(database, *, expected_revisions=None):
    """Own the writer snapshot before a compound operation prepares its changes."""
    invocation = current_invocation(database)
    if invocation is not None:
        invocation.begin_write(expected_revisions=expected_revisions)
        with invocation.fail_on_error():
            writer = _MutationWrite(invocation.connection, invocation)
            yield writer
            writer.finish()
        return
    connection = database._connection()
    with database.writer_hold_scope():
        connection.execute('BEGIN IMMEDIATE')
        try:
            from daecore.memory.canonical._revisions import require_revisions

            require_revisions(connection, expected_revisions)
            writer = _MutationWrite(connection, None)
            yield writer
            writer.finish()
            connection.commit()
        except BaseException:
            connection.rollback()
            raise


@contextmanager
def mutation_transaction(database, records, events, *, expected_revisions=None, decision_participants=None):
    """Ordinary mutations retain the same transaction and attribution boundary."""
    with mutation_writer(database, expected_revisions=expected_revisions) as writer:
        from daecore.memory.canonical.correction.integrity import verified_retirement_write

        identities = {record.id for record in records}
        identities.update(event.record_id for event in events if event.record_id is not None)
        identities.update(expected_revisions or ())
        identities.update(decision_participants or ())
        with verified_retirement_write(writer.connection, identities, invocation=writer.invocation,
                                       rebind=decision_participants is not None):
            writer.set_changes(records, events)
            yield writer.connection


def runs_again(tool: str, arguments) -> bool:
    """Whether an identical call makes the same change once more instead of returning the first result. Only
    acknowledging a name, or withdrawing that, does."""
    return tool == RUNS_AGAIN_TOOL and arguments.get(RUNS_AGAIN_ARGUMENT) is not None


def _recognized_arguments(tool, arguments) -> dict:
    """The arguments as the request key holds them."""
    recognized = dict(arguments)
    if tool == 'remember' and recognized.get('readopt') is None:
        # No adoption has one form, so a receipt saved before this argument existed still matches.
        recognized.pop('readopt', None)
    if runs_again(tool, recognized):
        # Each call gets a key of its own.
        recognized['attempt'] = secrets.token_hex(16)
    return recognized


class MutationInvocation:
    """Installation-local request recognition, atomic completion and guarded replay."""

    def __init__(self, store, tool: str, arguments: dict, *, agent=None, workspace_id=None,
                 model_attribution=None, authoring_client=None):
        if tool not in MUTATION_TOOLS:
            raise ValueError('not a registered memory mutation')
        # Replies name the public tool; the receipt and its request key, the stable operation.
        self.store, self.database, self.tool = store, store.database, tool
        self.operation = TOOL_OPERATIONS[tool]
        self.workspace_id = workspace_id
        self.model_attribution = deepcopy(model_attribution)
        self.authoring_client = authoring_client
        self.request_digest = self._request_key(arguments, agent)
        self.connection = None
        self.replay = None
        self.availability = 'unchanged'
        self.current: list[dict] = []
        self.references: set[str] = set()
        self._expected_revisions: dict[str, str] = {}
        self._expected_absent: frozenset[str] = frozenset()
        self._checked_revisions: dict[str, str] = {}
        self.started = self.finished = self.failed = False
        self._pending_cancellation = None
        self._complete_cancellation = None
        self._resources = ExitStack()

    def _request_key(self, arguments, agent) -> str:
        """What an identical call shares. Agent and workspace limit recognition; they authenticate nothing."""
        request = {'operation': self.operation, 'arguments': _recognized_arguments(self.tool, arguments),
                   'agent': agent, 'workspace': self.workspace_id}
        try:
            encoded = canonical_json(request).encode('utf-8')
        except (TypeError, ValueError) as exc:
            raise MutationRetryError('invalid_request', 'Mutation arguments must be finite, valid UTF-8 JSON values.',
                                     field='arguments') from exc
        return hmac.new(self.database._key, b'invocation-request-v1:' + encoded, hashlib.sha256).hexdigest()

    def __enter__(self):
        from daecore.storage.database import open_encrypted_db

        try:
            require_operation_authority(Authority.CANONICAL_STORE, Effect.MUTATE)
            if current_invocation() is not None:
                raise RuntimeError('memory mutation invocations cannot be nested')
            self.store.finish_check()  # Wait before taking the retry slot, which another edit may need.
            self.database._connection()  # provision/validate before opening a private handle
            stripe = int(self.request_digest[:2], 16) % _LEASE_STRIPES
            _enter_slot(self._resources, self.store._access_home / '.mutation-requests' / f'{stripe:02x}.lock')
            self.connection = open_encrypted_db(self.database.store_path, self.database._key, durability='full')
            self._resources.callback(self.connection.close)
            token = _ACTIVE.set(self)
            self._resources.callback(_ACTIVE.reset, token)
            with self.store._locked():
                self._reserve()
            return self
        except BaseException:
            self._resources.close()
            raise

    def _reserve(self):
        connection, now = self.connection, receipts.now_ms()
        try:
            connection.execute('BEGIN IMMEDIATE')
            finished = receipts.reserve(connection, self.request_digest, self.operation, now)
            if finished is not None:
                self.replay, self.availability, self.current = receipts.replay(
                    self.database, connection, finished, self.tool)
            connection.commit()
        except BaseException:
            connection.rollback()
            raise

    def __exit__(self, *exception):
        if self.finished or self._pending_cancellation is None:
            self._release()
        else:
            self._report_recovery(*exception[:2])

    def _report_recovery(self, kind, error):
        """Turn every ordinary failure after a sealed intent into its accepted recovery,
        including an expired hour or a reply that was refused."""
        try:
            self._release()
        except Exception as cleanup:
            raise self._pending_cancellation from cleanup
        if kind is None:
            raise self._pending_cancellation
        if issubclass(kind, Exception):
            raise self._pending_cancellation from error

    def _release(self):
        try:
            if not self.finished and self.connection is not None:
                self.connection.rollback()
        finally:
            self._resources.close()

    @property
    def _settled(self) -> bool:
        """Whether this request already has its answer or failed, so it can no longer change memory."""
        return self.replay is not None or self.finished or self.failed

    @contextmanager
    def fail_on_error(self):
        """End this request when the work inside fails, so that nothing of it can commit."""
        try:
            yield
        except BaseException:
            self.failed = True
            raise

    @property
    def _active(self) -> bool:
        """Whether this is the request that runs now, and it is still open."""
        return current_invocation() is self and not self._settled

    def retain_cancellation(self, correction_id, generation, complete):
        """Pair a sealed cross-store intent with this invocation's actual commit."""
        accepted = self._active and self._pending_cancellation is None and callable(complete)
        if not accepted:
            raise RuntimeError('cancellation intent requires one active unfinished invocation')
        note_saving()
        self._pending_cancellation = CancellationRecoveryPending(correction_id, generation)
        self._complete_cancellation = complete

    def on_rollback(self, callback):
        """Discard caller-owned temporary state unless this invocation commits."""
        if not self._active:
            raise RuntimeError('rollback cleanup requires an active, unfinished mutation')
        if not callable(callback):
            raise TypeError('rollback cleanup must be callable')
        self._resources.callback(lambda: None if self.finished else callback())

    @property
    def reviewed_memory_ids(self):
        """All memories whose state the caller used to authorize this edit, across its write batches."""
        return self._expected_revisions.keys() | self._checked_revisions.keys()

    def expect_revisions(self, revisions: dict[str, str], *, absent=()) -> None:
        """Name the reviewed state of each target before a compound correction stages any write.

        The writer transaction checks it, so preparation still runs unlocked. Later stages may
        repeat a token, but never replace it with one for their own uncommitted edits.
        """
        from daecore.memory.records.revisions import MemoryRevisionError, require_revision_token

        if self.started or self._settled:
            raise RuntimeError('reviewed preimages must be declared before mutation')
        for record_id, value in revisions.items():
            token = require_revision_token(value)
            if self._expected_revisions.get(record_id, token) != token:
                raise MemoryRevisionError('invalid_request', 'One target has conflicting reviewed-state tokens.',
                                          field='targets')
        reviewed, absent = {**self._expected_revisions, **revisions}, self._expected_absent.union(absent)
        if not absent.isdisjoint(reviewed):
            raise MemoryRevisionError('invalid_request', 'One target is both reviewed and expected to be absent.',
                                      field='targets')
        self._expected_revisions, self._expected_absent = reviewed, absent

    def retain_before_write(self, resource):
        """Keep an earlier lock-order resource until this invocation finishes.

        An operation can return before its receipt commits. Its index publication lease must outlive that
        and close after the canonical writer lock, so no source write can invalidate its dependency proof.
        """
        if self.started or self._settled:
            raise RuntimeError('mutation coordination must precede the canonical write')
        return self._resources.enter_context(resource)

    def _check_revisions(self, expected):
        from daecore.memory.canonical._revisions import require_revisions
        from daecore.memory.records.revisions import MemoryRevisionError

        unchecked = {}
        for record_id, token in (expected or {}).items():
            if record_id not in self._checked_revisions:
                unchecked[record_id] = token
            elif self._checked_revisions[record_id] != token:
                raise MemoryRevisionError(
                    'invalid_request', 'A mutation cannot replace its checked preimage with another token.',
                    field='targets',
                )
        require_revisions(self.connection, unchecked)
        self._checked_revisions.update(unchecked)

    def begin_write(self, *, expected_revisions=None):
        if self._settled:
            raise RuntimeError('a completed or failed invocation cannot mutate memory')
        if not self.started:
            self._start_write(expected_revisions)
            return
        if not self.connection.in_transaction:
            raise RuntimeError('mutation transaction ended before its outcome')
        with self.fail_on_error():
            self._check_revisions(expected_revisions)

    def _start_write(self, expected_revisions):
        from daecore.memory.canonical._revisions import require_absent

        # The calling domain owner may already hold this reentrant lock. Keep
        # one extra scope until the outcome is validated and committed.
        self._resources.enter_context(self.store._locked())
        self.connection.execute('BEGIN IMMEDIATE')
        self.started = True
        with self.fail_on_error():
            self._check_revisions(self._expected_revisions)
            self._check_revisions(expected_revisions)
            require_absent(self.connection, self._expected_absent)

    def _is_own_actor(self, metadata) -> bool:
        return 'model' in metadata and metadata.get('client') == self.authoring_client

    def attribute_writer(self, metadata):
        """Attach this invocation's model evidence to its own actor, preserving any existing evidence."""
        from daecore.memory.records.authoring import (
            MODEL_ATTRIBUTION_KEY,
            validate_model_attribution,
        )

        if self.model_attribution is None or not self._is_own_actor(metadata):
            return metadata
        evidence = validate_model_attribution(self.model_attribution, model=metadata['model'])
        if metadata.get(MODEL_ATTRIBUTION_KEY, evidence) != evidence:
            raise ValueError('a mutation cannot rewrite existing model evidence')
        return {**metadata, MODEL_ATTRIBUTION_KEY: evidence}

    def attribute_events(self, events):
        for event in events:
            event.metadata = self.attribute_writer(event.metadata)

    def bind_changes(self, records, events):
        for record in records:
            self.references.add(record.id)
            self.references.update(durable_record_references(record.to_dict()))
        for event in events:
            self.references.add(event.record_id)
            self.references.update(durable_event_references(event.to_dict()))

    def complete(self, packet: dict, record_ids):
        """Save an already validated, body-free successful outcome atomically."""
        if not packet['ok'] or packet['tool'] != self.tool:
            raise ValueError('only this invocation\'s successful outcome may commit')
        self.begin_write()  # successful no-ops still get a durable outcome
        named = self._named_records(set(record_ids))
        if not receipts.finish(self.connection, self.request_digest, packet['outcome'], named.result(packet)):
            self.connection.rollback()
            self.failed = True
            raise MutationRetryError(
                'retry_window_closed',
                'The hour in which an identical call counts as a retry ended while this call ran, '
                'so nothing was written. Retry the identical call; it now runs as a new action.',
                retryable=True,
            )
        named.save(self.connection, self.request_digest)
        if not named.available:
            self.availability = 'unavailable'
        note_saving()
        self.connection.commit()
        self.finished = True
        self._finish_cancellation()

    def _named_records(self, required):
        """Every record this change names, as it leaves them.

        A successful no-op can release the domain lock before its outcome is
        saved. Erasure/withdrawal in that gap still wins disclosure.
        """
        from daecore.memory.consent import imported_record_is_eligible

        self.references.update(required)
        named = receipts.NamedRecords(self.database)
        for reference in sorted(self.references):
            record = self.database.get_record(reference)
            if record is not None and imported_record_is_eligible(record):
                named.add(record)
            elif record is not None or reference in required:
                named.available = False
        return named

    def _finish_cancellation(self):
        if self._complete_cancellation is None:
            return
        try:
            self._complete_cancellation()
        except Exception:  # noqa: BLE001 - warm admission retries post-commit authority bookkeeping
            pass  # The change and its receipt are already committed.
