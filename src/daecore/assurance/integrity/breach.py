"""Fail-closed integrity breach state and trusted-restore resolution."""
from __future__ import annotations

import hashlib
import json
import os
import threading
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from daecore import file_probe
from daecore.time_utils import format_time, utc_now

BREACH_SENTINEL_FILENAME = '.breach_active'
"""Plaintext sentinel file under ``~/.daecore/``.

Existence + payload signals an active breach. Plaintext (not encrypted)
because the breach itself is loud and operator-visible; the sentinel's
purpose is to survive the encrypted-store being unreadable. No secrets
stored.
"""

_VOLATILE_BREACHES: dict[str, BreachState] = {}
_VOLATILE_BREACH_LOCK = threading.RLock()


class BreachKind(str):
    LEDGER_INTEGRITY = 'ledger_integrity'
    PAGE_CHECKSUM_MISMATCH = 'page_checksum_mismatch'
    SCHEMA_VALIDATION = 'schema_validation'


@dataclass(frozen=True, slots=True)
class BreachState:
    """Snapshot of the daemon's breach state."""

    active: bool
    kind: str | None = None
    stream: str | None = None
    row_index: int | None = None
    detected_at: str | None = None
    expected: str | None = None
    actual: str | None = None
    affected_paths: tuple[str, ...] = field(default_factory=tuple)
    detail: str | None = None

    @classmethod
    def healthy(cls) -> BreachState:
        return cls(active=False)

    def to_payload(self) -> dict[str, Any]:
        d = asdict(self)
        d['affected_paths'] = list(self.affected_paths)
        return d


class BreachWatcher:
    """Holds the canonical breach state + dispatches detection.

    The home sentinel is the normal durable state; an emergency copy in the
    external lifecycle-control root carries the same state only when the home
    cannot publish it. Detection is based on verifiable encrypted-page and
    ledger proofs; file mtimes are not integrity evidence.
    """

    def __init__(
        self,
        home: Path | str,
        *,
        fallback_path: Path | str | None = None,
    ):
        self.home = Path(home)
        self.sentinel_path = self.home / BREACH_SENTINEL_FILENAME
        self._fallback_path_override = (
            None if fallback_path is None else Path(fallback_path)
        )

    def _fallback_path(self) -> Path | None:
        """Return the content-free emergency latch outside the store home."""
        if self._fallback_path_override is not None:
            return self._fallback_path_override
        try:
            from daecore.lifecycle_gate import lifecycle_state_dir

            home_key = os.path.normcase(str(self.home.resolve(strict=False)))
            digest = hashlib.sha256(home_key.encode("utf-8")).hexdigest()[:32]
            return lifecycle_state_dir() / "breaches" / f"{digest}.json"
        except (OSError, RuntimeError, ValueError):
            # Startup already fails closed when the lifecycle-control root is
            # invalid. Direct read-only callers can still inspect the primary
            # sentinel without manufacturing a second failure here.
            return None

    def _volatile_key(self) -> str:
        return os.path.normcase(str(self.sentinel_path.absolute()))

    def _volatile_state(self) -> BreachState | None:
        with _VOLATILE_BREACH_LOCK:
            return _VOLATILE_BREACHES.get(self._volatile_key())

    def _remember_volatile(self, state: BreachState) -> None:
        with _VOLATILE_BREACH_LOCK:
            key = self._volatile_key()
            if state.active:
                _VOLATILE_BREACHES[key] = state
            else:
                _VOLATILE_BREACHES.pop(key, None)

    # ------------------------------------------------------------------
    # Persistent state — sentinel file
    # ------------------------------------------------------------------

    def current_state(self) -> BreachState:
        """Read the process latch, primary sentinel, or emergency latch."""
        volatile = self._volatile_state()
        if volatile is not None:
            return volatile
        paths = [self.sentinel_path]
        fallback = self._fallback_path()
        if fallback is not None:
            paths.append(fallback)
        for path in paths:
            state = self._read_state(path)
            if state is not None:
                return state
        return BreachState.healthy()

    @staticmethod
    def _read_state(path: Path) -> BreachState | None:
        try:
            payload = json.loads(path.read_text(encoding='utf-8'))
        except FileNotFoundError:
            return None
        except (OSError, ValueError):
            # Sentinel exists but is unreadable — TREAT AS active breach.
            # The sentinel must fail visibly; do not silently unblock recall
            # when the operator
            # may have been tampering with the sentinel itself.
            return BreachState(
                active=True,
                kind=BreachKind.SCHEMA_VALIDATION,
                detail='breach sentinel exists but is unreadable',
                detected_at=format_time(utc_now()),
            )
        if not isinstance(payload, dict):
            return BreachState(
                active=True,
                kind=BreachKind.SCHEMA_VALIDATION,
                detail='breach sentinel is not an object',
                detected_at=format_time(utc_now()),
            )
        return BreachState(
            # Trusted recovery removes the file. Any surviving sentinel is an
            # active denial even if its body was altered to claim otherwise.
            active=True,
            kind=payload.get('kind'),
            stream=payload.get('stream'),
            row_index=payload.get('row_index'),
            detected_at=payload.get('detected_at'),
            expected=payload.get('expected'),
            actual=payload.get('actual'),
            affected_paths=tuple(payload.get('affected_paths') or ()),
            detail=payload.get('detail'),
        )

    @staticmethod
    def _write_state(path: Path, state: BreachState) -> None:
        from daecore._atomic_file import publish_bytes
        from daecore.private_files import control_directory

        payload = json.dumps(state.to_payload(), indent=2, sort_keys=True).encode('utf-8')
        with control_directory(path.parent, create=True):
            publish_bytes(path, payload)

    def _persist_state(self, state: BreachState) -> bool:
        """Write or clear the breach sentinel atomically.

        The sentinel is a security-critical artifact: a concurrent
        reader observing a half-written file would synthesize a
        ``kind=schema_validation`` breach (see :meth:`current_state`)
        and mask the real breach kind. The write path therefore goes
        through ``tmp + os.replace`` so the sentinel transitions
        atomically between observable states.

        The clear path tolerates Windows ``PermissionError`` (another
        process holding the sentinel open for read): a failed unlink
        leaves the sentinel in place; the next trusted-restore clear attempt
        retries idempotently rather than silently unblocking reads.
        """
        if state.active:
            # Latch the current process before touching disk. If the home is
            # unwritable, every BreachWatcher for this home still refuses
            # recall while the publication error is surfaced and retried.
            self._remember_volatile(state)
            try:
                self._write_state(self.sentinel_path, state)
            except OSError as primary_error:
                fallback = self._fallback_path()
                if fallback is not None:
                    try:
                        self._write_state(fallback, state)
                    except OSError:
                        pass
                # The emergency latch preserves denial across restart, but the
                # failed primary publication remains an operator-visible fault.
                raise primary_error
            return True
        cleared = True
        paths = [self.sentinel_path]
        fallback = self._fallback_path()
        if fallback is not None:
            paths.append(fallback)
        for path in paths:
            try:
                if not file_probe.path_exists(path):
                    continue
                path.unlink()
            except FileNotFoundError:
                continue
            except OSError:
                # A concurrent reader or permission fault leaves the durable
                # denial in place; trusted restore retries idempotently.
                cleared = False
        if not cleared:
            return False
        self._remember_volatile(state)
        return True

    def record_integrity_failure(self, reason_code: str) -> BreachState:
        """Persist a content-free sentinel when encrypted assurance proof fails."""
        if not reason_code or not reason_code.replace("_", "").isalnum():
            raise ValueError("integrity failure reason must be a stable reason code")
        state = BreachState(
            active=True,
            kind=BreachKind.LEDGER_INTEGRITY,
            stream="assurance_ledger",
            detected_at=format_time(utc_now()),
            detail=reason_code,
        )
        self._persist_state(state)
        return state

    def record_page_integrity_failure(self, reason_code: str) -> BreachState:
        """Persist a content-free page-integrity breach after observation seals."""
        if not reason_code or not reason_code.replace("_", "").isalnum():
            raise ValueError("page-integrity reason must be a stable reason code")
        state = BreachState(
            active=True,
            kind=BreachKind.PAGE_CHECKSUM_MISMATCH,
            detected_at=format_time(utc_now()),
            detail=reason_code,
        )
        self._persist_state(state)
        return state

    # ------------------------------------------------------------------
    # Refuse-recall gate
    # ------------------------------------------------------------------

    def assert_recall_allowed(self) -> None:
        """Raise :class:`BreachRefusedError` when a breach is active."""
        state = self.current_state()
        if not state.active:
            return
        raise BreachRefusedError(
            f'recall refused: breach active (kind={state.kind!r}; '
            f'detected_at={state.detected_at}; detail={state.detail!r}). '
            'Run `daecore doctor`, then restore a trusted checkpoint '
            'with `daecore memory restore` if integrity is not proven.',
            state=state,
        )

    # ------------------------------------------------------------------
    # Trusted recovery
    # ------------------------------------------------------------------

    def clear_verified_recovery(self) -> BreachState:
        """Persist a healthy gate after the integrity owner verifies recovery."""
        previous = self.current_state()
        if not previous.active:
            return previous
        healthy = BreachState.healthy()
        if not self._persist_state(healthy):
            raise RuntimeError(
                "breach sentinel remains active after trusted restore"
            )
        return healthy


class BreachRefusedError(RuntimeError):
    """Recall refused because a breach is active.

    Caller surfaces this as a structured Doctor signal and owner-specific
    trusted-checkpoint recovery action.
    """

    def __init__(self, message: str, *, state: BreachState):
        super().__init__(message)
        self.state = state


__all__ = [
    'BREACH_SENTINEL_FILENAME',
    'BreachKind',
    'BreachRefusedError',
    'BreachState',
    'BreachWatcher',
]
