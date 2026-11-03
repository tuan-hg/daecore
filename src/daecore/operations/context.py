"""Runtime-minted operation context and authority capability."""
from __future__ import annotations

import contextvars
import secrets
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field

from daecore.operations.contract import (
    Authority,
    Effect,
    Initiator,
    OperationDescriptor,
    OperationPolicyBinding,
    Posture,
)
from daecore.operations.errors import OperationAuthorityError
from daecore.operations.lease import OperationAdmissionLease, acquire_operation_admission_lease

_current_context: contextvars.ContextVar[OperationContext | None] = contextvars.ContextVar(
    "daecore_operation_context",
    default=None,
)
_MINT_TOKEN = object()


@dataclass
class OperationContext:
    descriptor: OperationDescriptor
    initiator: Initiator
    correlation_id: str
    registry_generation: str
    effective_posture: Posture
    started_monotonic: float = field(default_factory=time.monotonic)
    _preparing_checkpoint: bool = field(default=False, init=False, repr=False)
    deadline_monotonic: float | None = None
    cli_exit_code: int | None = None
    _content_commit: tuple[str, int, int] | None = field(default=None, init=False, repr=False)
    _capability: object = field(default_factory=object, repr=False)
    _nonce: str = field(default_factory=lambda: secrets.token_hex(16), repr=False)
    _lease: OperationAdmissionLease | None = field(default=None, repr=False)
    _admission_parent: OperationContext | None = field(default=None, repr=False)
    _active: bool = field(default=True, repr=False)
    _admission_suspended: bool = field(default=False, repr=False)
    _offline_ready: bool = field(default=False, repr=False)
    _offline_phase: str | None = field(default=None, repr=False)
    _mint_token: object | None = field(default=None, repr=False)

    def __post_init__(self) -> None:
        if self._mint_token is not _MINT_TOKEN:
            raise OperationAuthorityError(
                "operation contexts may only be minted by central admission"
            )

    def __reduce__(self):
        raise TypeError("operation contexts are process-local and cannot be serialized")

    @property
    def content_commit(self):
        """The last content-generation commit this operation actually completed."""
        return self._content_commit

    def note_content_commit(self, home: str, generation: int):
        # This is post-commit result bookkeeping, never admission authority.
        # Publication snapshots copy the marker before leaving preparation.
        sequence = self._content_commit[2] + 1 if self._content_commit is not None else 1
        self._content_commit = home, generation, sequence

    @property
    def active(self) -> bool:
        return self._active and not self._admission_suspended and (
            self._lease is None or self._lease.active
        ) and (self._admission_parent is None or self._admission_parent.active)

    @property
    def has_admission_lease(self) -> bool:
        """Whether an admission lease is bound to this context."""
        return self._lease is not None

    @property
    def read_only(self) -> bool:
        """This reader entered after Doctor closed write admission."""
        return self._lease is not None and self._lease.read_only

    @property
    def admission_suspended(self) -> bool:
        """Whether this context yielded its shared lease to a child operation."""
        return self._active and self._admission_suspended

    @property
    def offline_ready(self) -> bool:
        return self._offline_ready and self.active

    def bind_admission_lease(self, lease: OperationAdmissionLease) -> None:
        if not self._active or self._lease is not None:
            raise OperationAuthorityError("operation context cannot bind another lease")
        posture = self.descriptor.minimum_posture
        if posture in {Posture.OFFLINE, Posture.RESTRICTED_READ} and not lease.exclusive:
            raise OperationAuthorityError(
                f"{posture.value} operation requires an exclusive lease"
            )
        if posture is Posture.OFFLINE and lease.observation:
            raise OperationAuthorityError('offline operation requires global exclusion')
        if posture is Posture.LIVE and lease.exclusive:
            raise OperationAuthorityError("live operation cannot bind an exclusive lease")
        self._lease = lease
        self._admission_suspended = False
        self._offline_ready = posture is Posture.OFFLINE and lease.exclusive
        if self._offline_ready:
            self._offline_phase = "entering"

    def acquire_exclusive_admission(self, *, timeout_sec: float) -> bool:
        """Take and bind exclusive admission; False when live holders outlast ``timeout_sec``."""
        lease = acquire_operation_admission_lease(exclusive=True, timeout_sec=timeout_sec)
        if lease is None:
            return False
        try:
            self.bind_admission_lease(lease)
        except BaseException:
            lease.release()
            raise
        return True

    def borrow_admission_lease(self, parent: OperationContext) -> None:
        """Borrow lock custody, never another operation's authority.

        A queued diagnostic must let existing live work finish its internal
        steps. The parent's exact lease remains the lifetime boundary, even
        if that parent later suspends and acquires a different lease.
        """
        if (not self.active or self.has_admission_lease
                or self.initiator is not Initiator.INTERNAL
                or self.descriptor.minimum_posture is not Posture.LIVE
                or self.descriptor.safe_during_maintenance
                or not parent.active or not parent.has_admission_lease
                or parent.descriptor.minimum_posture is not Posture.LIVE
                or parent.descriptor.safe_during_maintenance or parent.read_only):
            raise OperationAuthorityError('only active writable live custody can be borrowed')
        self._lease = parent._lease
        self._admission_parent = parent

    def release_admission_lease(self) -> None:
        """Release the bound cross-process lease without forging a new context."""
        lease, self._lease = self._lease, None
        borrowed = self._admission_parent is not None
        self._admission_parent = None
        if borrowed:
            self._admission_suspended = True
        self._offline_ready = False
        self._offline_phase = None
        if lease is not None and not borrowed:
            lease.release()

    def suspend_admission_lease(self) -> None:
        """Yield one live shared lease and make this context unusable.

        A coordinator uses this only while a separately admitted child process
        needs a stronger posture.  Re-entry must go through central admission;
        merely binding another lock would skip the durable maintenance checks.
        """
        if self._admission_parent is not None:
            raise OperationAuthorityError('borrowed admission cannot suspend its parent')
        if not self.active or self._lease is None:
            raise OperationAuthorityError(
                "operation context has no active admission lease to suspend"
            )
        if self._lease.exclusive:
            raise OperationAuthorityError(
                "exclusive operation admission cannot be delegated"
            )
        lease, self._lease = self._lease, None
        self._admission_suspended = True
        self._offline_ready = False
        self._offline_phase = None
        lease.release()

    def _set_offline_phase(self, phase: str) -> None:
        """Bind mutation authority to the durable maintenance phase.

        The maintenance coordinator calls this only after persisting the
        matching manifest transition. It is an in-process misuse guard, not a
        security boundary against hostile package code.
        """
        if not self.offline_ready:
            raise OperationAuthorityError(
                "offline phase cannot advance without exclusive admission"
            )
        normalized = str(phase).strip()
        if normalized not in {
            "entering",
            "fenced",
            "cutover",
            "verifying",
            "rollback",
            "reopening",
            "recovery_required",
        }:
            raise OperationAuthorityError("offline operation phase is invalid")
        self._offline_phase = normalized

    def require(self, authority: Authority, effect: Effect) -> None:
        if not self.active:
            raise OperationAuthorityError("operation context is inactive or lost its lease")
        if self.descriptor.minimum_posture is Posture.OFFLINE and not self.offline_ready:
            raise OperationAuthorityError("offline operation has not entered its exclusive fence")
        recovery_preparation = (
            authority is Authority.RECOVERY_ARTIFACT
            and effect is Effect.MUTATE
            and self._offline_phase == "fenced"
        )
        recovery_finalization = (
            authority is Authority.RECOVERY_ARTIFACT
            and effect is Effect.DESTROY
            and self._offline_phase in {"verifying", "reopening"}
        )
        # External launch settings adopt the verified selection; changing
        # them cannot change the data identity that was just verified.
        host_activation = (
            authority is Authority.HOST_INTEGRATION
            and effect is Effect.MUTATE
            and self._offline_phase in {"verifying", "reopening"}
        )
        checkpoint_bookkeeping = (
            self._preparing_checkpoint
            and self._offline_phase == 'fenced'
            and (
                (authority is Authority.CANONICAL_STORE and effect is Effect.MUTATE)
                or authority is Authority.RECOVERY_ARTIFACT
            )
        )
        if (
            self.descriptor.minimum_posture is Posture.OFFLINE
            and effect is not Effect.OBSERVE
            and self._offline_phase not in {"cutover", "rollback"}
            and not recovery_preparation
            and not recovery_finalization
            and not host_activation
            and not checkpoint_bookkeeping
        ):
            raise OperationAuthorityError(
                "offline mutation requires a durable cutover or rollback phase"
            )
        if not self.descriptor.permits(authority, effect):
            raise OperationAuthorityError(
                f"{self.descriptor.operation_type} lacks {authority.value}:{effect.value}"
            )

    def close(self) -> None:
        if not self._active:
            return
        self._active = False
        self.release_admission_lease()

    def policy_binding(self) -> OperationPolicyBinding:
        if not self.active:
            raise OperationAuthorityError("inactive operation has no usable policy binding")
        return OperationPolicyBinding(
            operation_type=self.descriptor.operation_type,
            descriptor_schema_version=self.descriptor.schema_version,
            descriptor_hash=self.descriptor.descriptor_hash,
            registry_generation=self.registry_generation,
            effective_posture=self.effective_posture,
            resource_profile=self.descriptor.resource_claim.profile,
        )


def current_operation_context() -> OperationContext | None:
    return _current_context.get()


@contextmanager
def checkpoint_preparation_scope() -> Iterator[None]:
    """Let the checkpoint owner record its bookkeeping before model/data cutover.

    This does not enlarge the descriptor's claims or admit another actor.
    Runtime, index and configuration mutation remain blocked. Only the
    existing checkpoint engine enters this scope around its sealed snapshot.
    """
    current = current_operation_context()
    if current is None or current.descriptor.minimum_posture is not Posture.OFFLINE:
        yield
        return
    if not current.offline_ready:
        raise OperationAuthorityError('checkpoint preparation requires a fenced offline owner')
    if current._offline_phase in {'cutover', 'rollback'}:
        # Recovery may adopt before preparation finished; the ordinary mutation
        # guard already permits bookkeeping in these durable phases.
        yield
        return
    if current._offline_phase != 'fenced':
        raise OperationAuthorityError('checkpoint preparation requires a fenced offline owner')
    if not all(current.descriptor.permits(authority, effect) for authority, effect in (
        (Authority.CANONICAL_STORE, Effect.MUTATE), (Authority.RECOVERY_ARTIFACT, Effect.MUTATE),
    )):
        raise OperationAuthorityError('checkpoint preparation exceeds the operation grant')
    previous = current._preparing_checkpoint
    current._preparing_checkpoint = True
    try:
        yield
    finally:
        current._preparing_checkpoint = previous


def _mint_operation_context(
    *,
    descriptor: OperationDescriptor,
    initiator: Initiator,
    correlation_id: str,
    registry_generation: str,
    effective_posture: Posture,
    deadline_monotonic: float | None,
) -> OperationContext:
    return OperationContext(
        descriptor=descriptor,
        initiator=initiator,
        correlation_id=correlation_id,
        registry_generation=registry_generation,
        effective_posture=effective_posture,
        deadline_monotonic=deadline_monotonic,
        _mint_token=_MINT_TOKEN,
    )


def require_operation_authority(authority: Authority, effect: Effect) -> OperationContext:
    context = current_operation_context()
    if context is None:
        raise OperationAuthorityError("protected mutation requires an admitted operation context")
    context.require(authority, effect)
    return context


@contextmanager
def activate_operation_context(context: OperationContext) -> Iterator[OperationContext]:
    if not context.active:
        raise OperationAuthorityError("cannot activate an inactive operation context")
    token = _current_context.set(context)
    try:
        yield context
    finally:
        _current_context.reset(token)


@contextmanager
def diagnostic_log_write():
    """Do not let late read telemetry change a subject Doctor is observing.

    Ordinary admitted work already holds write permission. Transport audit
    may run after that scope closes, so it must acquire its own short lease.
    Logs are best effort; this never suppresses canonical or assurance writes.
    """
    context = current_operation_context()
    if context is not None and context.active and context.has_admission_lease:
        yield not context.read_only
        return
    from daecore.operations.lease import acquire_diagnostic_log_lease

    lease = acquire_diagnostic_log_lease()
    try:
        yield lease is not None
    finally:
        if lease is not None:
            lease.release()


__all__ = [
    "OperationContext",
    "activate_operation_context",
    "checkpoint_preparation_scope",
    "current_operation_context",
    "diagnostic_log_write",
    "require_operation_authority",
]
