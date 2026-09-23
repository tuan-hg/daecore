"""One durable outcome for an explicitly retried memory mutation.

A short reservation binds the key to the request. Preparation and inference run
without the canonical writer lock. The first domain write opens one private
transaction and retains the writer lock until the validated outcome is saved.
Staged corrections therefore commit with their outcome or roll back together;
other readers cannot observe their uncommitted rows through a shared connection.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import secrets
import time
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from uuid import RFC_4122, UUID

from daecore._exclusive_lock import LockHeldError, acquire_lease
from daecore.memory.reference_cleanup import durable_event_references, durable_record_references
from daecore.operations.context import require_operation_authority
from daecore.operations.contract import Authority, Effect
from daecore.storage.invocation_schema import MUTATION_TOOLS, RETRY_WINDOW_MS

_ACTIVE: ContextVar[MutationInvocation | None] = ContextVar('memory_mutation_invocation', default=None)
_LEASE_STRIPES = 64
_PRUNE_BATCH = 256


class MutationRetryError(ValueError):
    def __init__(self, code: str, message: str, *, retryable: bool = False):
        super().__init__(message)
        self.code, self.retryable = code, retryable


@dataclass(frozen=True)
class MutationKey:
    value: UUID
    created_ms: int

    @property
    def expires_ms(self) -> int:
        return self.created_ms + RETRY_WINDOW_MS

    @classmethod
    def parse(cls, raw: str) -> MutationKey:
        try:
            value = UUID(raw) if isinstance(raw, str) else None
        except (ValueError, AttributeError):
            value = None
        if (value is None or value.version != 7 or value.variant != RFC_4122
                or str(value) != raw.lower()):
            raise MutationRetryError(
                'invalid_idempotency_key',
                'idempotency_key must be a caller-generated UUIDv7 with its actual creation time. '
                'Keep the same key and arguments for a retry; create a new key for a new action.',
            )
        return cls(value, value.int >> 80)


def _now_ms() -> int:
    return time.time_ns() // 1_000_000


def new_mutation_key() -> str:
    """Create a caller's UUIDv7 on Python versions without uuid.uuid7.

    This is a client utility, never a server fallback for a missing retry key.
    The caller keeps it with its request until it receives a durable result.
    """
    return str(UUID(int=(_now_ms() << 80) | (7 << 76) | (secrets.randbits(12) << 64)
                    | (2 << 62) | secrets.randbits(62)))


def invalidate_invocations(connection, *, previous_checked_ms: int = 0) -> int:
    """Fence outstanding keys in the caller's store-replacement transaction."""
    if not connection.in_transaction:
        raise RuntimeError('retry invalidation must share the replacement transaction')
    row = connection.execute('SELECT checked_ms FROM mutation_invocation_clock WHERE singleton=1').fetchone()
    if row is None:
        raise RuntimeError('mutation retry admission clock is missing')
    boundary = max(_now_ms(), int(row[0]), previous_checked_ms)
    connection.execute('DELETE FROM mutation_invocation_references')
    connection.execute('DELETE FROM mutation_invocations')
    connection.execute('UPDATE mutation_invocation_clock SET checked_ms=?,not_before_ms=? WHERE singleton=1',
                       (boundary, boundary))
    return boundary


def _canonical(value) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(',', ':'), allow_nan=False)


def current_invocation(backend=None):
    invocation = _ACTIVE.get()
    return invocation if invocation is not None and (backend is None or invocation.backend is backend) else None


@contextmanager
def mutation_transaction(backend, records, events):
    """The three memory-write owners join the admitted invocation transaction."""
    invocation = current_invocation(backend)
    if invocation is not None:
        invocation.begin_write()
        try:
            yield invocation.connection
            invocation.bind_changes(records, events)
        except BaseException:
            invocation.failed = True
            raise
        return
    connection = backend._connection()
    try:
        connection.execute('BEGIN IMMEDIATE')
        yield connection
        connection.commit()
    except BaseException:
        connection.rollback()
        raise


class MutationInvocation:
    """Installation-local key admission, atomic completion and guarded replay."""

    def __init__(self, store, raw_key: str, operation: str, arguments: dict, *, workspace_id=None):
        if operation not in MUTATION_TOOLS:
            raise ValueError('not a registered memory mutation')
        self.store, self.backend, self.operation = store, store.backend, operation
        self.workspace_id = workspace_id
        self.key = MutationKey.parse(raw_key)
        self.key_digest = self._digest(b'invocation-key-v1:', self.key.value.bytes)
        try:
            encoded = _canonical({'operation': operation, 'arguments': arguments}).encode('utf-8')
        except (TypeError, ValueError) as exc:
            raise MutationRetryError('invalid_request', 'Mutation arguments must be finite, valid UTF-8 JSON values.') from exc
        self.intent_digest = self._digest(b'invocation-intent-v1:', encoded)
        self.connection = None
        self.replay = None
        self.availability = 'unchanged'
        self.references: set[str] = set()
        self.started = self.finished = self.failed = False
        self._resources = ExitStack()

    def _digest(self, domain: bytes, value: bytes) -> str:
        return hmac.new(self.backend._key, domain + value, hashlib.sha256).hexdigest()

    def __enter__(self):
        from daecore.storage.encrypted import open_encrypted_db

        try:
            require_operation_authority(Authority.CANONICAL_STORE, Effect.MUTATE)
            if current_invocation() is not None:
                raise RuntimeError('memory mutation invocations cannot be nested')
            self.backend._connection()  # provision/validate before opening a private handle
            directory = (self.store._access_home or self.store.memory_dir) / '.mutation-requests'
            directory.mkdir(parents=True, exist_ok=True)
            stripe = int(self.key_digest[:2], 16) % _LEASE_STRIPES
            try:
                self._resources.enter_context(acquire_lease(directory / f'{stripe:02x}.lock', exclusive=True))
            except LockHeldError as exc:
                raise MutationRetryError(
                    'mutation_in_progress',
                    'A mutation holds this bounded retry slot. Retry later with the same key and arguments.',
                    retryable=True,
                ) from exc
            self.connection = open_encrypted_db(self.backend.store_path, self.backend._key, durability='full')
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
            if not self.finished and self.connection is not None:
                self.connection.rollback()
        finally:
            self._resources.close()

    def _clock(self, now: int) -> tuple[int, int]:
        row = self.connection.execute(
            'SELECT checked_ms, not_before_ms FROM mutation_invocation_clock WHERE singleton=1',
        ).fetchone()
        if row is None:
            raise RuntimeError('mutation retry admission clock is missing')
        checked, floor = int(row[0]), int(row[1])
        if now < checked:
            raise MutationRetryError(
                'mutation_clock_regressed',
                'The installation clock is earlier than its durable retry watermark. '
                'Correct the clock, then retry the original key; no mutation was applied.', retryable=True,
            )
        return checked, floor

    def _check_key_time(self, now: int, floor: int) -> None:
        if self.key.created_ms <= floor:
            raise MutationRetryError(
                'idempotency_key_invalidated',
                'This key predates a store replacement. Inspect current state before deciding on a new action.',
            )
        if now >= self.key.expires_ms:
            raise MutationRetryError(
                'idempotency_key_expired',
                'This key expired three days after creation. Inspect current state before deciding on a new action; '
                'expiry does not mean the earlier request failed.',
            )
        if self.key.created_ms > now:
            raise MutationRetryError(
                'idempotency_key_in_future',
                'The key creation time is in the future. Check the caller and installation clocks.', retryable=True,
            )

    def _reserve(self):
        connection, now = self.connection, _now_ms()
        refusal = None
        try:
            connection.execute('BEGIN IMMEDIATE')
            _, floor = self._clock(now)
            connection.execute('UPDATE mutation_invocation_clock SET checked_ms=? WHERE singleton=1', (now,))
            # Persist observed expiry even when this request is refused; a later
            # clock reversal cannot re-admit a key whose result was pruned.
            try:
                self._check_key_time(now, floor)
                row = connection.execute('SELECT * FROM mutation_invocations WHERE key_digest=?', (self.key_digest,)).fetchone()
                if row is not None and (row['operation'] != self.operation or row['intent_digest'] != self.intent_digest):
                    raise MutationRetryError(
                        'idempotency_key_conflict',
                        'This key already names a different request. Use the original arguments for a retry '
                        'or a new key for a deliberate new action.',
                    )
                if row is None:
                    connection.execute(
                        'INSERT INTO mutation_invocations(key_digest,intent_digest,operation,created_ms) VALUES (?,?,?,?)',
                        (self.key_digest, self.intent_digest, self.operation, self.key.created_ms),
                    )
                elif row['outcome'] is not None:
                    self.replay = self._disclose(row)
            except MutationRetryError as exc:
                refusal = exc
            # A total order makes both statements prune the same bounded batch.
            expired = ('SELECT key_digest FROM mutation_invocations WHERE created_ms<=? '
                       'ORDER BY created_ms, key_digest LIMIT ?')
            bounds = (now - RETRY_WINDOW_MS, _PRUNE_BATCH)
            connection.execute(f'DELETE FROM mutation_invocation_references WHERE key_digest IN ({expired})', bounds)
            connection.execute(f'DELETE FROM mutation_invocations WHERE key_digest IN ({expired})', bounds)
            connection.commit()
        except BaseException:
            connection.rollback()
            raise
        if refusal is not None:
            raise refusal

    def _disclose(self, row):
        from daecore.sync.consent import imported_record_is_eligible

        available = row['result_json'] is not None
        for ref in self.connection.execute(
            'SELECT * FROM mutation_invocation_references WHERE key_digest=?', (self.key_digest,),
        ).fetchall():
            record = self.backend.get_record(ref['record_id'])
            if (record is None or record.incarnation_id != ref['incarnation_id']
                    or not imported_record_is_eligible(record)):
                available = False
                break
            if self._revision(record) != ref['revision']:
                self.availability = 'changed'
        if available:
            return json.loads(row['result_json'])
        self.availability = 'unavailable'
        return {'tool': self.operation, 'outcome': row['outcome'], 'ok': True, 'duration_ms': 0.0}

    def begin_write(self):
        if self.replay is not None or self.finished or self.failed:
            raise RuntimeError('a completed or failed invocation cannot mutate memory')
        if self.started:
            if not self.connection.in_transaction:
                raise RuntimeError('mutation transaction ended before its outcome')
            return
        # The calling domain owner may already hold this reentrant lock. Keep
        # one extra scope until the outcome is validated and committed.
        self._resources.enter_context(self.store._locked())
        now = _now_ms()
        _, floor = self._clock(now)
        try:
            self._check_key_time(now, floor)
        except MutationRetryError:
            self.connection.execute('BEGIN IMMEDIATE')
            self.connection.execute('UPDATE mutation_invocation_clock SET checked_ms=? WHERE singleton=1', (now,))
            self.connection.commit()
            self.failed = True
            raise
        self.connection.execute('BEGIN IMMEDIATE')
        self.started = True

    def bind_changes(self, records, events):
        for record in records:
            self.references.add(record.id)
            self.references.update(durable_record_references(record.to_dict()))
        for event in events:
            self.references.add(event.record_id)
            self.references.update(durable_event_references(event.to_dict()))

    @staticmethod
    def _revision(record) -> str:
        return hashlib.sha256(_canonical(record.to_dict()).encode('utf-8')).hexdigest()

    def complete(self, packet: dict, record_ids):
        """Save an already validated, body-free successful outcome atomically."""
        from daecore.sync.consent import imported_record_is_eligible

        if not packet['ok'] or packet['tool'] != self.operation:
            raise ValueError('only this invocation\'s successful outcome may commit')
        self.begin_write()  # successful no-ops still get a durable outcome
        now = _now_ms()
        _, floor = self._clock(now)
        try:
            self._check_key_time(now, floor)
        except MutationRetryError:
            self.connection.rollback()
            self.failed = True
            self.connection.execute('BEGIN IMMEDIATE')
            self.connection.execute('UPDATE mutation_invocation_clock SET checked_ms=? WHERE singleton=1', (now,))
            self.connection.commit()
            raise
        required = set(record_ids)
        self.references.update(required)
        rows = []
        available = True
        for reference in sorted(self.references):
            record = self.backend.get_record(reference)
            if record is None or not imported_record_is_eligible(record):
                if reference in required or record is not None:
                    available = False
            else:
                rows.append((self.key_digest, record.id, record.incarnation_id, self._revision(record)))
        if available:
            self.connection.executemany(
                'INSERT INTO mutation_invocation_references(key_digest,record_id,incarnation_id,revision) VALUES (?,?,?,?)', rows,
            )
        else:
            # A successful no-op can release the domain lock before its outcome
            # is saved. Erasure/withdrawal in that gap still wins disclosure.
            self.availability = 'unavailable'
        self.connection.execute(
            'UPDATE mutation_invocations SET outcome=?,result_json=? WHERE key_digest=? AND outcome IS NULL',
            (packet['outcome'], _canonical(packet) if available else None, self.key_digest),
        )
        self.connection.execute('UPDATE mutation_invocation_clock SET checked_ms=? WHERE singleton=1', (now,))
        self.connection.commit()
        self.finished = True
