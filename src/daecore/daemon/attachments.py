"""Daemon attachment registry — demand lifetime in one authority.

The daemon lives while real work holds it: an authenticated renewable
conversation lease or an in-flight public request. Host application
processes, TCP sockets, and health probes
are deliberately NOT attachments. The shipped stdio relay explicitly turns
its proved pipe lifetime into a renewable conversation lease; an arbitrary
HTTP connection does not. When the
final attachment disappears the registry arms one fixed product-owned
grace period; a new valid attachment cancels the pending shutdown, and
its expiry hands control to the shutdown routine the daemon installed
(which drains through the ordinary drain/quiescence machinery).

``[daemon] keep_running = true`` suppresses final-detach shutdown for the
life of the process. It changes nothing about how the process was started:
resident mode begins only after a demand start.

The registry is in-memory with server-monotonic deadlines. Durable logs
are diagnostic elsewhere; nothing here is lifetime authority across a
restart. Lease identifiers are opaque and never leave the process except
to the client that owns them; snapshots expose counts only.
"""

from __future__ import annotations

import threading
import time
import uuid
from collections.abc import Callable

from daecore import exception_text
from daecore.relay_support.diagnostics import stderr_note

FINAL_DETACH_GRACE_SEC = 30.0
"""Fixed final-detach grace. Product-owned; deliberately not configurable."""

LEASE_TTL_SEC = 30.0
"""Lifetime granted per acquire/renew. A client that stops renewing expires.

A host may kill its relay without closing the pipe, so no release arrives;
this bound is then how long the dead session still counts as connected. The
relay renews at a third of the lifetime the daemon answers.
"""

ATTACHMENT_KINDS = frozenset({'conversation', 'operation'})


class AttachmentRegistry:
    """Tracks durable leases and in-flight request spans; drives shutdown.

    One instance per daemon process. ``install_shutdown`` wires the routine
    that the expiry evaluator invokes exactly once; until it is installed the
    registry observes but never shuts down (boot ordering: the HTTP listener
    and readiness state come up first).
    """

    def __init__(
        self,
        *,
        keep_running: bool = False,
        grace_sec: float = FINAL_DETACH_GRACE_SEC,
        lease_ttl_sec: float = LEASE_TTL_SEC,
        monotonic: Callable[[], float] = time.monotonic,
    ) -> None:
        self._keep_running = bool(keep_running)
        self._grace_sec = float(grace_sec)
        self._lease_ttl_sec = float(lease_ttl_sec)
        self._monotonic = monotonic
        self._cond = threading.Condition()
        self._leases: dict[str, dict] = {}
        self._active_requests = 0
        self._last_demand = self._monotonic()
        self._service_started = False
        self._force_nonresident = False
        self._grace_armed_at: float | None = None
        self._closed = False
        self._shutdown: Callable[..., bool | None] | None = None
        self._shutdown_fired = False
        self._evaluator: threading.Thread | None = None
        self._attach_token: str | None = None
        # Authenticators already accepted, each kept until the bucket that
        # issued its answer can no longer verify. The map grows only with
        # tickets that proved the secret, so an unauthenticated flood cannot
        # fill or evict it; expired entries are pruned on insert.
        self._spent: dict[str, float] = {}
        # Telemetry: when demand last reached zero (the final detach that
        # armed the grace) and whether that moment still owes an event. The
        # evaluator emits outside the lock so lease traffic never waits on I/O.
        self._final_detach_at: float | None = None
        self._final_detach_pending = False

    # ------------------------------------------------------------- wiring

    def install_attach_token(self, token: str) -> None:
        """Bind this run's attachment secret (published in the pidfile)."""
        with self._cond:
            self._attach_token = token
            self._spent.clear()

    def issue_challenge(self, client_nonce) -> str | None:
        """Answer a client nonce with this bucket's challenge answer.

        ``None`` when the nonce is malformed or no secret is installed; the
        route turns that into a refusal. Issuance keeps no state and proves
        nothing about the caller.
        """
        from daecore.relay_support.protocol import challenge_answer, challenge_bucket, is_nonce

        if not is_nonce(client_nonce):
            return None
        with self._cond:
            secret = self._attach_token
            now = self._monotonic()
        if not secret:
            return None
        return challenge_answer(secret, client_nonce, challenge_bucket(now))

    def ticket_valid(self, ticket) -> bool:
        """Single-use, constant-time check of a presented per-frame ticket.

        The answer must belong to the current or previous bucket and recompute
        from this run's secret, the authenticator must match, and the ticket
        must not have been accepted before within its window.
        """
        from daecore.relay_support.protocol import (
            CHALLENGE_TTL_SEC,
            challenge_answer_bucket,
            challenge_answer_matches,
            challenge_bucket,
            client_ticket_mac,
            parse_ticket,
            proof_matches,
        )

        parsed = parse_ticket(ticket)
        if parsed is None:
            return False
        client_nonce, answer, mac = parsed
        issued = challenge_answer_bucket(answer)
        with self._cond:
            secret = self._attach_token
            now = self._monotonic()
        if not secret or issued is None:
            return False
        current = challenge_bucket(now)
        if issued not in (current, current - 1):
            return False
        if not challenge_answer_matches(secret, client_nonce, answer):
            return False
        if not proof_matches(client_ticket_mac(secret, client_nonce, answer), mac):
            return False
        with self._cond:
            for spent in [key for key, until in self._spent.items() if until <= now]:
                del self._spent[spent]
            if mac in self._spent:
                return False
            self._spent[mac] = (issued + 2) * CHALLENGE_TTL_SEC
        return True

    def install_shutdown(self, shutdown: Callable[..., bool | None]) -> None:
        """Install the process shutdown attempt.

        A callback returns ``False`` only when shutdown was safely aborted
        because admitted work did not reach a safe boundary. The registry then
        reopens and applies a fresh grace before trying again. A successful
        production callback exits the process and never returns.
        """
        with self._cond:
            self._shutdown = shutdown
            self._cond.notify_all()
        self._ensure_evaluator()

    def request_exit(self, reason: str) -> bool:
        """Run the installed shutdown for an authenticated stop request.

        The caller holds the drain it needs, so the attempt adopts it. It runs
        on its own thread because a successful shutdown never returns. False
        means no shutdown is installed yet.
        """
        with self._cond:
            shutdown = self._shutdown
        if shutdown is None:
            return False
        threading.Thread(
            target=shutdown, args=(reason,), kwargs={'adopt': True},
            name='daecore-stop-request', daemon=True,
        ).start()
        return True

    def mark_service_started(self, *, force_nonresident: bool = False) -> None:
        """Begin lifetime accounting; an unclaimed daemon may now age out.

        ``force_nonresident`` is reserved for a listener whose attachable
        pidfile could not be published. Resident mode cannot keep such an
        unreachable process alive indefinitely.
        """
        with self._cond:
            self._service_started = True
            self._force_nonresident = bool(force_nonresident)
            self._cond.notify_all()
        self._ensure_evaluator()

    def supervise_in_current_thread(self, *, force_nonresident: bool = False) -> None:
        """Run lifetime evaluation on the caller after a thread-start failure.

        The serve path already has a dedicated pidfile-publication thread. If
        the process cannot allocate the evaluator thread after the listener is
        live, that existing thread becomes the evaluator instead of leaving an
        attachable daemon with no lease-expiry or final-detach owner.

        This is deliberately blocking: in production a successful shutdown
        exits the process, while an active lease or request keeps this caller
        parked in the same condition loop the evaluator thread would use.
        """
        with self._cond:
            if self._evaluator is not None:
                raise RuntimeError('attachment evaluator is already running')
            self._service_started = True
            self._force_nonresident = bool(force_nonresident)
            self._evaluator = threading.current_thread()
            self._cond.notify_all()
        self._run_evaluator()

    # ------------------------------------------------------------- leases

    def acquire(self, kind: str, *, lease_key: str | None = None) -> dict | None:
        """Grant a lease, or recover the live one whose reply this pipe missed.

        Only an authenticated conversation can supply a retry key. Keep it
        with the lease so release and expiry also discard the association.
        """
        if kind not in ATTACHMENT_KINDS:
            raise ValueError(f'unknown attachment kind: {kind!r}')
        if lease_key is not None:
            from daecore.relay_support.protocol import is_nonce

            if kind != 'conversation' or not is_nonce(lease_key):
                raise ValueError('invalid conversation lease key')
        with self._cond:
            if self._closed:
                return None
            self._prune_locked()
            attachment_id = None
            if lease_key is not None:
                attachment_id = next((aid for aid, lease in self._leases.items()
                                      if lease['lease_key'] == lease_key), None)
            if attachment_id is None:
                attachment_id = uuid.uuid4().hex
            self._last_demand = self._monotonic()
            self._leases[attachment_id] = {
                'kind': kind,
                'lease_key': lease_key,
                'deadline': self._last_demand + self._lease_ttl_sec,
            }
            self._grace_armed_at = None
            self._cond.notify_all()
        return {'attachment_id': attachment_id, 'expires_in_sec': self._lease_ttl_sec}

    def renew(self, attachment_id: str) -> dict | None:
        """Extend one live lease; None for unknown/expired/after shutdown."""
        with self._cond:
            if self._closed:
                return None
            self._prune_locked()
            lease = self._leases.get(attachment_id)
            if lease is None:
                return None
            lease['deadline'] = self._monotonic() + self._lease_ttl_sec
            self._cond.notify_all()
        return {'attachment_id': attachment_id, 'expires_in_sec': self._lease_ttl_sec}

    def release(self, attachment_id: str) -> bool:
        with self._cond:
            removed = self._leases.pop(attachment_id, None) is not None
            if removed:
                self._cond.notify_all()
        return removed

    # ------------------------------------------------------------ requests

    def begin_request(self) -> None:
        """Count one in-flight public request as live demand."""
        with self._cond:
            self._active_requests += 1
            self._grace_armed_at = None
            self._cond.notify_all()

    def end_request(self, *, content_call: bool = False) -> None:
        with self._cond:
            if self._active_requests > 0:
                self._active_requests -= 1
                if content_call:
                    self._last_demand = self._monotonic()
            self._cond.notify_all()

    # ----------------------------------------------------------- observing

    def _quiet_seconds(self, now: float) -> float | None:
        if self._active_requests or self._closed:
            return None
        return max(0.0, now - self._last_demand)

    def wait_for_quiet(self, timeout: float) -> float:
        """Give active requests a bounded head start. Idle sessions never hold up background work."""
        with self._cond:
            if timeout > 0 and self._active_requests:
                self._cond.wait_for(lambda: self._closed or not self._active_requests, timeout)
            return self._quiet_seconds(self._monotonic()) or 0.0

    def request_quiet(self) -> tuple[float, bool] | None:
        """Time since a session opened or a call finished, and whether a session is live.

        In-flight requests always count as busy. Renewing a session between
        calls keeps it attached without resetting the quiet period.
        """
        with self._cond:
            now = self._monotonic()
            quiet = self._quiet_seconds(now)
            if quiet is None:
                return None
            return quiet, any(lease['deadline'] > now for lease in self._leases.values())

    def snapshot(self) -> dict:
        """Content-free lifetime facts for /health and status."""
        with self._cond:
            now = self._monotonic()
            counts = {kind: 0 for kind in sorted(ATTACHMENT_KINDS)}
            for lease in self._leases.values():
                if lease['deadline'] > now:
                    counts[lease['kind']] += 1
            grace_remaining = None
            if self._grace_armed_at is not None and not self._closed:
                grace_remaining = max(
                    0.0, self._grace_sec - (now - self._grace_armed_at)
                )
            return {
                'keep_running': self._keep_running,
                'attachments': counts,
                'active_requests': self._active_requests,
                'final_detach_grace_sec': self._grace_sec,
                'grace_remaining_sec': grace_remaining,
                'shutdown_pending': self._closed,
            }

    # ----------------------------------------------------------- evaluator

    def _ensure_evaluator(self) -> None:
        with self._cond:
            if (
                self._evaluator is not None
                or (self._keep_running and not self._force_nonresident)
            ):
                return
            evaluator = threading.Thread(
                target=self._run_evaluator, name='daecore-attachments', daemon=True,
            )
            self._evaluator = evaluator
            try:
                evaluator.start()
            except BaseException:
                # A failed thread start must remain retryable. Leaving the
                # unstarted object installed would make every later wiring
                # call believe lifetime evaluation was active while no grace
                # or lease expiry could ever fire.
                self._evaluator = None
                raise

    def _run_evaluator(self) -> None:
        while True:
            fire = False
            emit_detach = False
            with self._cond:
                if self._closed:
                    return
                wait = self._evaluate_locked()
                emit_detach = self._final_detach_pending
                self._final_detach_pending = False
                if emit_detach:
                    # Leave the lock first: the event write is I/O, and the
                    # loop re-evaluates afterwards because a new attachment may
                    # already have cancelled the grace this detach armed.
                    pass
                elif wait is None:
                    self._cond.wait()
                    continue
                elif wait > 0:
                    self._cond.wait(timeout=wait)
                    continue
                else:
                    # Grace expired with the registry still empty.
                    self._closed = True
                    fire = self._shutdown is not None and not self._shutdown_fired
                    if fire:
                        self._shutdown_fired = True
                    shutdown = self._shutdown
            if emit_detach:
                self._emit_final_detach()
                continue
            if fire and shutdown is not None:
                try:
                    completed = shutdown('final-detach')
                except Exception as exc:  # noqa: BLE001 - retry a failed shutdown attempt
                    stderr_note(
                        'daecore: final-detach shutdown attempt failed '
                        f'({exception_text.reason(exc)}); retrying after grace',
                        bounded=True,
                    )
                    completed = False
                if completed is False:
                    # A stuck request or durable unit must neither be killed
                    # nor leave the daemon permanently draining. The shutdown
                    # callback has reopened admission; re-arm from a fresh
                    # grace and let a new attachment cancel it normally.
                    with self._cond:
                        self._closed = False
                        self._shutdown_fired = False
                        self._grace_armed_at = self._monotonic()
                        self._cond.notify_all()
                    # This evaluator already owns the supervision loop. Keep
                    # using it instead of trying to allocate a replacement
                    # thread from inside the thread whose shutdown attempt
                    # just aborted.
                    continue
            return

    def detached_duration_sec(self) -> float | None:
        """Seconds since demand last reached zero, or None while demand is held."""
        with self._cond:
            if self._grace_armed_at is None or self._final_detach_at is None:
                return None
            return max(0.0, self._monotonic() - self._final_detach_at)

    def _emit_final_detach(self) -> None:
        """Record the final detach that armed the grace; content-free."""
        try:
            import os

            from daecore.observability.event_log import append_daemon_event

            append_daemon_event(
                'lifecycle.final_detach', 'info',
                pid=os.getpid(), grace_sec=self._grace_sec,
            )
        except Exception:  # noqa: BLE001 - telemetry never disturbs lifetime
            pass

    def _stop_for_tests(self) -> None:
        """Stop a waiting evaluator without invoking process shutdown."""
        with self._cond:
            self._shutdown = None
            self._closed = True
            self._cond.notify_all()

    def _prune_locked(self) -> None:
        """Drop expired leases so a crashed client releases without a call."""
        now = self._monotonic()
        expired = [
            attachment_id
            for attachment_id, lease in self._leases.items()
            if lease['deadline'] <= now
        ]
        for attachment_id in expired:
            del self._leases[attachment_id]

    def _evaluate_locked(self) -> float | None:
        """Return seconds until the next decision, or None to wait for events.

        0 or negative means the grace deadline has passed and shutdown fires.
        """
        now = self._monotonic()
        self._prune_locked()
        if not self._service_started or self._shutdown is None:
            return None
        if self._keep_running and not self._force_nonresident:
            self._grace_armed_at = None
            return None
        if self._leases or self._active_requests > 0:
            self._grace_armed_at = None
            next_expiry = min(
                (lease['deadline'] for lease in self._leases.values()),
                default=None,
            )
            if self._active_requests > 0 or next_expiry is None:
                # Requests end via explicit notification; an empty lease set
                # with requests in flight has no deadline to sleep toward.
                return None
            return max(0.05, next_expiry - now)
        if self._grace_armed_at is None:
            self._grace_armed_at = now
            self._final_detach_at = now
            self._final_detach_pending = True
        return self._grace_sec - (now - self._grace_armed_at)


_registry: AttachmentRegistry | None = None
_registry_lock = threading.Lock()


def get_registry() -> AttachmentRegistry | None:
    """The process registry, or None outside a daemon serve context."""
    with _registry_lock:
        return _registry


def install_registry(registry: AttachmentRegistry) -> AttachmentRegistry:
    """Bind the daemon's registry; the serve path calls this exactly once."""
    global _registry
    with _registry_lock:
        _registry = registry
    return registry


def reset_registry_for_tests() -> None:
    global _registry
    with _registry_lock:
        previous = _registry
        _registry = None
    if previous is not None:
        previous._stop_for_tests()
