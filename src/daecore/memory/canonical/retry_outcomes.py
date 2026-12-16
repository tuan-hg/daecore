"""Memory mutations as recognized requests: reserved, committed in one transaction, replayed when repeated.

An identical call (same tool, arguments, agent and workspace) within one hour
of the first attempt is a retry: it returns that attempt's committed outcome
instead of writing again. After the hour an identical call is a new action, and
an attempt still running when the hour ends commits nothing. Acknowledging
code references, or withdrawing that, is never recognized: it changes no memory
revision, so a retry looks like a repeat after the opposite change. Each sets
the named state, so it simply runs again.

A short reservation binds the request. Preparation and inference run without
the canonical writer lock. The first domain write opens one private transaction
and retains the writer lock until the validated outcome is saved. Staged
corrections therefore commit with their outcome or roll back together; other
readers cannot observe their uncommitted rows through a shared connection.

A retry that finds its bounded retry slot held -- usually by the attempt it
repeats, still writing -- waits up to five seconds for it, within the request's
own deadline less the time the write itself may need, and then replays that
attempt's committed outcome. A slot still held after the wait is refused as
retryable.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import secrets
import time
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from copy import deepcopy

from daecore._exclusive_lock import LockHeldError, acquire_lease
from daecore.memory.canonical.errors import CancellationRecoveryPending, MemoryStoreLockError
from daecore.memory.canonical.reference_cleanup import (
    durable_event_references,
    durable_record_references,
)
from daecore.memory.canonical.retry_outcome_schema import (
    MUTATION_TOOLS,
    RETRY_WINDOW_MS,
    TOOL_OPERATIONS,
    canonical_json,
)
from daecore.operations.context import require_operation_authority
from daecore.operations.contract import Authority, Effect

_ACTIVE: ContextVar[MutationInvocation | None] = ContextVar('memory_mutation_invocation', default=None)
_LEASE_STRIPES = 64
_PRUNE_BATCH = 256
RETRY_SLOT_WAIT_SECONDS = 5.0
"""The longest a request outside a tool call waits for another holder of its retry slot."""
_WAIT_POLL_SECONDS = 0.05


class MutationRetryError(ValueError):
    def __init__(self, code: str, message: str, *, retryable: bool = False, field: str | None = None):
        super().__init__(message)
        self.code, self.retryable, self.field = code, retryable, field


def _now_ms() -> int:
    return time.time_ns() // 1_000_000


def _delete_invocations(connection, selection: str, parameters=()) -> None:
    """Delete the selected invocations; the store does not cascade to references."""
    connection.execute(f'DELETE FROM mutation_invocation_references WHERE request_digest IN ({selection})', parameters)
    connection.execute(f'DELETE FROM mutation_invocations WHERE request_digest IN ({selection})', parameters)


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
        try:
            writer = _MutationWrite(invocation.connection, invocation)
            yield writer
            writer.finish()
        except BaseException:
            invocation.failed = True
            raise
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
        from daecore.memory.canonical.correction_integrity import verified_retirement_write

        identities = {record.id for record in records}
        identities.update(event.record_id for event in events if event.record_id is not None)
        identities.update(expected_revisions or ())
        identities.update(decision_participants or ())
        with verified_retirement_write(writer.connection, identities, invocation=writer.invocation,
                                       rebind=decision_participants is not None):
            writer.set_changes(records, events)
            yield writer.connection


def _recover_cancellation_audit(database, connection, decision, audit, *, events=()):
    """Complete an interrupted retry receipt in the same recovered canonical write.

    The permanent intent can outlive the bounded request slot. An expired or
    absent slot is not recreated, and an already committed outcome is retained.
    """
    if audit.retry_digest is None:
        return
    row = connection.execute(
        'SELECT operation,created_ms,outcome FROM mutation_invocations WHERE request_digest=?',
        (audit.retry_digest,),
    ).fetchone()
    if (row is None or row['operation'] != TOOL_OPERATIONS['revert_correction'] or row['outcome'] is not None
            or _now_ms() - int(row['created_ms']) >= RETRY_WINDOW_MS):
        return
    from daecore.memory.canonical._revisions import receipt_revisions
    from daecore.memory.consent import imported_record_is_eligible
    from daecore.memory.records.contracts import MemoryEventType
    from daecore.memory.records.correction_history.contracts import WinnerDisposition

    refs, retained, restored, retired, positions = decision.reference_map, [], [], [], {}
    available = True
    for part in decision.participants:
        if part.role == 'winner' and decision.winner_disposition is WinnerDisposition.CREATED:
            continue
        ref = refs[part.commitment]
        record = database.get_record(ref.record_id) if ref.record_id is not None else None
        if record is None or record.incarnation_id != ref.incarnation_id or not imported_record_is_eligible(record):
            available = False
            break
        retained.append(record)
        if part.role == 'target':
            restored.append(record.id)
        elif decision.winner_disposition is WinnerDisposition.REOPENED_RETIRED:
            retired.append(record.id)
        latest = database.latest_transition_for_record(record.id)
        positions[record.id] = latest.position if latest else 0
    packet = {'tool': 'revert_correction', 'ok': True, 'outcome': 'reverted', 'duration_ms': 0.0,
              'correction_id': decision.correction_id, 'restored': restored,
              'removed_count': int(decision.winner_disposition is WinnerDisposition.CREATED),
              'memory_revisions': receipt_revisions(connection, tuple(record.id for record in retained)),
              '_correction_positions': positions, '_authoring_notices': []}
    if retired:
        packet['retired'] = retired
    # The citations the finished undo removed, read from its own citation event, as an uninterrupted undo reports them.
    if removed := [edge for event in events if event.event_type is MemoryEventType.CITATIONS_CHANGED
                   and (event.metadata or {}).get('operation') == 'revert'
                   and (event.metadata or {}).get('correction_id') == decision.correction_id
                   for edge in event.metadata.get('removed', ())]:
        packet['citations_removed'] = removed
    connection.execute('UPDATE mutation_invocations SET outcome=?,result_json=? WHERE request_digest=?',
                       ('reverted', canonical_json(packet) if available else None, audit.retry_digest))
    if available:
        connection.executemany(
            'INSERT INTO mutation_invocation_references(request_digest,record_id,incarnation_id,revision) VALUES (?,?,?,?)',
            [(audit.retry_digest, record.id, record.incarnation_id, MutationInvocation._revision(record))
             for record in retained],
        )


def recover_cancellation_outcome(database, connection, decision, *, events=()):
    """Complete each interrupted retry receipt of ``decision``; ``events`` are those its recovered write added."""
    for audit in decision.audits:
        _recover_cancellation_audit(database, connection, decision, audit, events=events)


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
        arguments = dict(arguments)
        if tool == 'remember' and arguments.get('readopt') is None:
            # No adoption intent has one representation. Existing one-hour
            # receipts must still recognize an ordinary save after this
            # optional argument is added to the tool's bound defaults.
            arguments.pop('readopt', None)
        if tool == 'annotate_memory' and arguments.get('references') is not None:
            # A name acknowledgment or its withdrawal: a fresh key makes every
            # call new, as the module docstring explains.
            arguments['attempt'] = secrets.token_hex(16)
        # Attribution scopes recognition to one agent and workspace; it
        # authenticates nothing.
        try:
            encoded = canonical_json({
                'operation': self.operation, 'arguments': arguments, 'agent': agent, 'workspace': workspace_id,
            }).encode('utf-8')
        except (TypeError, ValueError) as exc:
            raise MutationRetryError('invalid_request', 'Mutation arguments must be finite, valid UTF-8 JSON values.',
                                     field='arguments') from exc
        self.request_digest = hmac.new(self.database._key, b'invocation-request-v1:' + encoded, hashlib.sha256).hexdigest()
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
        self.cancellation_completion_pending = False
        self._resources = ExitStack()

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

    def __exit__(self, *exception):
        try:
            try:
                if not self.finished and self.connection is not None:
                    self.connection.rollback()
            finally:
                self._resources.close()
        except Exception as cleanup:
            if self._pending_cancellation is not None and not self.finished:
                raise self._pending_cancellation from cleanup
            raise
        if self._pending_cancellation is not None and not self.finished:
            # Every ordinary failure after intent discloses accepted recovery,
            # including an expired receipt window or renderer refusal.
            kind, error = exception[:2]
            if kind is None:
                raise self._pending_cancellation
            if issubclass(kind, Exception):
                raise self._pending_cancellation from error

    def retain_cancellation(self, correction_id, generation, complete):
        """Pair a sealed cross-store intent with this invocation's actual commit."""
        if (current_invocation() is not self or self.finished or self.failed or self.replay is not None
                or self._pending_cancellation is not None or not callable(complete)):
            raise RuntimeError('cancellation intent requires one active unfinished invocation')
        self._pending_cancellation = CancellationRecoveryPending(correction_id, generation)
        self._complete_cancellation = complete

    def on_rollback(self, callback):
        """Discard caller-owned temporary state unless this invocation commits."""
        if current_invocation() is not self or self.finished or self.failed or self.replay is not None:
            raise RuntimeError('rollback cleanup requires an active, unfinished mutation')
        if not callable(callback):
            raise TypeError('rollback cleanup must be callable')
        self._resources.callback(lambda: None if self.finished else callback())

    def _reserve(self):
        connection, now = self.connection, _now_ms()
        try:
            connection.execute('BEGIN IMMEDIATE')
            # A total order makes both statements prune the same bounded batch.
            _delete_invocations(
                connection,
                'SELECT request_digest FROM mutation_invocations WHERE created_ms<=? '
                'ORDER BY created_ms, request_digest LIMIT ?',
                (now - RETRY_WINDOW_MS, _PRUNE_BATCH),
            )
            row = connection.execute(
                'SELECT * FROM mutation_invocations WHERE request_digest=?', (self.request_digest,),
            ).fetchone()
            if row is not None and now - int(row['created_ms']) >= RETRY_WINDOW_MS:
                _delete_invocations(connection, '?', (self.request_digest,))  # a new action
                row = None
            if row is None:
                connection.execute(
                    'INSERT INTO mutation_invocations(request_digest,operation,created_ms) VALUES (?,?,?)',
                    (self.request_digest, self.operation, now),
                )
            elif row['outcome'] is not None:
                self.replay = self._disclose(row)
            connection.commit()
        except BaseException:
            connection.rollback()
            raise

    def _disclose(self, row):
        from daecore.memory.consent import imported_record_is_eligible
        from daecore.memory.correction_state import current_memory_state

        available = row['result_json'] is not None
        saved = json.loads(row['result_json']) if available else {}
        positions = saved.pop('_correction_positions', {})
        receipt_revisions = dict(saved.get('memory_revisions', {}))
        if saved.get('id') and saved.get('memory_revision'):
            receipt_revisions[saved['id']] = saved['memory_revision']
        changed = []
        for ref in self.connection.execute(
            'SELECT * FROM mutation_invocation_references WHERE request_digest=?', (self.request_digest,),
        ).fetchall():
            observation = self.database.observe_record(ref['record_id'])
            record = observation.record if observation is not None else None
            if (record is None or record.incarnation_id != ref['incarnation_id']
                    or not imported_record_is_eligible(record)):
                available = False
                break
            if (self._revision(record) != ref['revision']
                    or (record.id in receipt_revisions
                        and observation.memory_revision != receipt_revisions[record.id])):
                self.availability = 'changed'
                changed.append(observation)
        if available:
            for observation in changed:
                record = observation.record
                correction = (self.database.latest_transition_for_record(record.id, after=positions[record.id])
                              if record.id in positions else None)
                self.current.append(current_memory_state(
                    self.database, observation, include_correction=False, correction=correction,
                ))
            return saved
        self.availability = 'unavailable'
        return {'tool': self.tool, 'outcome': row['outcome'], 'ok': True, 'duration_ms': 0.0}

    @property
    def reviewed_memory_ids(self):
        """All memories whose state the caller used to authorize this edit, across its write batches."""
        return self._expected_revisions.keys() | self._checked_revisions.keys()

    def expect_revisions(self, revisions: dict[str, str], *, absent=()) -> None:
        """Bind reviewed preimages before a compound correction stages any write.

        Validation waits for the writer transaction, so inference/preparation
        still runs unlocked. Later stages may use the same checked preimage;
        they cannot replace it with a token for their own uncommitted edits.
        """
        from daecore.memory.records.revisions import MemoryRevisionError, require_revision_token

        if self.started or self.finished or self.failed or self.replay is not None:
            raise RuntimeError('reviewed preimages must be declared before mutation')
        for record_id, value in revisions.items():
            token = require_revision_token(value)
            prior = self._expected_revisions.get(record_id)
            if prior is not None and prior != token:
                raise MemoryRevisionError('invalid_request', 'One target has conflicting reviewed-state tokens.',
                                          field='targets')
        absent = frozenset(absent)
        if (self._expected_revisions.keys() | revisions.keys()) & (self._expected_absent | absent):
            raise MemoryRevisionError('invalid_request', 'One target is both reviewed and expected to be absent.',
                                      field='targets')
        self._expected_revisions.update(revisions)
        self._expected_absent |= absent

    def retain_before_write(self, resource):
        """Keep an earlier lock-order resource until this invocation finishes.

        A domain operation may return before its receipt commits. Its index
        publication lease must outlive that return and close after the canonical
        writer lock, so no source write can invalidate its dependency proof.
        """
        if self.started or self.finished or self.failed or self.replay is not None:
            raise RuntimeError('mutation coordination must precede the canonical write')
        return self._resources.enter_context(resource)

    def _check_revisions(self, expected):
        from daecore.memory.canonical._revisions import require_revisions
        from daecore.memory.records.revisions import MemoryRevisionError

        unchecked = {}
        for record_id, token in (expected or {}).items():
            if record_id in self._checked_revisions:
                if self._checked_revisions[record_id] != token:
                    raise MemoryRevisionError(
                        'invalid_request', 'A mutation cannot replace its checked preimage with another token.',
                        field='targets',
                    )
            else:
                unchecked[record_id] = token
        require_revisions(self.connection, unchecked)
        self._checked_revisions.update(unchecked)

    def begin_write(self, *, expected_revisions=None):
        if self.replay is not None or self.finished or self.failed:
            raise RuntimeError('a completed or failed invocation cannot mutate memory')
        if self.started:
            if not self.connection.in_transaction:
                raise RuntimeError('mutation transaction ended before its outcome')
            try:
                self._check_revisions(expected_revisions)
            except BaseException:
                self.failed = True
                raise
            return
        # The calling domain owner may already hold this reentrant lock. Keep
        # one extra scope until the outcome is validated and committed.
        self._resources.enter_context(self.store._locked())
        self.connection.execute('BEGIN IMMEDIATE')
        self.started = True
        try:
            from daecore.memory.canonical._revisions import require_absent

            self._check_revisions(self._expected_revisions)
            self._check_revisions(expected_revisions)
            require_absent(self.connection, self._expected_absent)
        except BaseException:
            self.failed = True
            raise

    def attribute_writer(self, metadata):
        """Attach this invocation's model evidence to its own actor, preserving any existing evidence."""
        from daecore.memory.records.authoring import (
            MODEL_ATTRIBUTION_KEY,
            validate_model_attribution,
        )

        if self.model_attribution is None or 'model' not in metadata or metadata.get('client') != self.authoring_client:
            return metadata
        evidence = validate_model_attribution(self.model_attribution, model=metadata['model'])
        if MODEL_ATTRIBUTION_KEY in metadata and metadata[MODEL_ATTRIBUTION_KEY] != evidence:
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

    @staticmethod
    def _revision(record) -> str:
        return hashlib.sha256(canonical_json(record.to_dict()).encode('utf-8')).hexdigest()

    def complete(self, packet: dict, record_ids):
        """Save an already validated, body-free successful outcome atomically."""
        from daecore.memory.consent import imported_record_is_eligible

        if not packet['ok'] or packet['tool'] != self.tool:
            raise ValueError('only this invocation\'s successful outcome may commit')
        self.begin_write()  # successful no-ops still get a durable outcome
        required = set(record_ids)
        self.references.update(required)
        rows = []
        positions = {}
        available = True
        for reference in sorted(self.references):
            record = self.database.get_record(reference)
            if record is None or not imported_record_is_eligible(record):
                if reference in required or record is not None:
                    available = False
            else:
                rows.append((self.request_digest, record.id, record.incarnation_id, self._revision(record)))
                # A body-free append position distinguishes corrections applied
                # after this result from old history, including winner-side reuse.
                latest = self.database.latest_transition_for_record(record.id)
                positions[record.id] = latest.position if latest else 0
        # The hour can end while the request runs, and another request may
        # already have pruned the binding. Saving then would leave an outcome no
        # retry can replay, or reference rows without their binding.
        if self.connection.execute(
            'UPDATE mutation_invocations SET outcome=?,result_json=? '
            'WHERE request_digest=? AND outcome IS NULL AND created_ms>?',
            (packet['outcome'], canonical_json({**packet, '_correction_positions': positions}) if available else None, self.request_digest,
             _now_ms() - RETRY_WINDOW_MS),
        ).rowcount != 1:
            self.connection.rollback()
            self.failed = True
            raise MutationRetryError(
                'retry_window_closed',
                'The hour in which an identical call counts as a retry ended while this call ran, '
                'so nothing was written. Retry the identical call; it now runs as a new action.',
                retryable=True,
            )
        if available:
            self.connection.executemany(
                'INSERT INTO mutation_invocation_references(request_digest,record_id,incarnation_id,revision) '
                'VALUES (?,?,?,?)', rows,
            )
        else:
            # A successful no-op can release the domain lock before its outcome
            # is saved. Erasure/withdrawal in that gap still wins disclosure.
            self.availability = 'unavailable'
        self.connection.commit()
        self.finished = True
        if self._complete_cancellation is not None:
            try:
                self._complete_cancellation()
            except Exception:  # noqa: BLE001 - warm admission retries post-commit authority bookkeeping
                # The canonical action and receipt are already committed.
                # Warm admission will retry this authority bookkeeping.
                self.cancellation_completion_pending = True
