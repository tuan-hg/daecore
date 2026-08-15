"""Fail-closed integrity breach state and operator acknowledgement."""
from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Protocol

from daecore.time_utils import format_time, utc_now

logger = logging.getLogger(__name__)

BREACH_SENTINEL_FILENAME = '.breach_active'
"""Plaintext sentinel file under ``~/.daecore/``.

Existence + payload signals an active breach. Plaintext (not encrypted)
because the breach itself is loud and operator-visible; the sentinel's
purpose is to survive the encrypted-store being unreadable. No secrets
stored.
"""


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
    acknowledged_at: str | None = None
    acknowledged_reason: str | None = None

    @classmethod
    def healthy(cls) -> BreachState:
        return cls(active=False)

    def to_payload(self) -> dict[str, Any]:
        d = asdict(self)
        d['affected_paths'] = list(self.affected_paths)
        return d


class _PageIntegrityChecker(Protocol):
    """Subset of :mod:`storage.encrypted` used by the page-checksum probe."""

    def __call__(self, conn: Any) -> bool: ...


class BreachWatcher:
    """Holds the canonical breach state + dispatches detection.

    The sentinel file is the durable state. Detection is based on verifiable
    encrypted-page and ledger proofs; file mtimes are not integrity evidence.
    """

    def __init__(self, home: Path | str):
        self.home = Path(home)
        self.sentinel_path = self.home / BREACH_SENTINEL_FILENAME

    # ------------------------------------------------------------------
    # Persistent state — sentinel file
    # ------------------------------------------------------------------

    def current_state(self) -> BreachState:
        """Read the current breach state from the sentinel file."""
        if not self.sentinel_path.exists():
            return BreachState.healthy()
        try:
            payload = json.loads(self.sentinel_path.read_text(encoding='utf-8'))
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
        return BreachState(
            active=bool(payload.get('active', True)),
            kind=payload.get('kind'),
            stream=payload.get('stream'),
            row_index=payload.get('row_index'),
            detected_at=payload.get('detected_at'),
            expected=payload.get('expected'),
            actual=payload.get('actual'),
            affected_paths=tuple(payload.get('affected_paths') or ()),
            detail=payload.get('detail'),
            acknowledged_at=payload.get('acknowledged_at'),
            acknowledged_reason=payload.get('acknowledged_reason'),
        )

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
        leaves the sentinel in place; the next ``acknowledge`` call
        retries idempotently rather than wedging the operator.
        """
        import os
        self.home.mkdir(parents=True, exist_ok=True)
        if state.active:
            payload = json.dumps(
                state.to_payload(), indent=2, sort_keys=True
            )
            tmp = self.sentinel_path.with_name(self.sentinel_path.name + '.tmp')
            tmp.write_text(payload, encoding='utf-8')
            os.replace(tmp, self.sentinel_path)
            return True
        elif self.sentinel_path.exists():
            try:
                self.sentinel_path.unlink()
            except PermissionError:
                # Windows: a concurrent reader has the sentinel open.
                # Leave the file in place; the next acknowledge retry
                # will idempotently clear it once the reader closes.
                return False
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
    # Detection — page checksum mismatch
    # ------------------------------------------------------------------

    def check_page_checksum(
        self,
        conn: Any,
        *,
        verifier: _PageIntegrityChecker | None = None,
        affected_path: str | None = None,
    ) -> BreachState:
        """Run SQLCipher's per-page integrity check via the encrypted module."""
        if verifier is None:
            from daecore.storage.encrypted import verify_page_integrity
            verifier = verify_page_integrity
        try:
            ok = verifier(conn)
        except Exception as exc:
            new_state = BreachState(
                active=True,
                kind=BreachKind.PAGE_CHECKSUM_MISMATCH,
                affected_paths=(affected_path,) if affected_path else (),
                detected_at=format_time(utc_now()),
                detail=(
                    f'page integrity check raised {type(exc).__name__}: {exc}'
                ),
            )
            self._persist_state(new_state)
            return new_state
        if not ok:
            new_state = BreachState(
                active=True,
                kind=BreachKind.PAGE_CHECKSUM_MISMATCH,
                affected_paths=(affected_path,) if affected_path else (),
                detected_at=format_time(utc_now()),
                detail='SQLCipher PRAGMA cipher_integrity_check reported failures',
            )
            self._persist_state(new_state)
            return new_state
        return self.current_state()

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
            f'Run `daecore doctor --fix` to review the breach.',
            state=state,
        )

    # ------------------------------------------------------------------
    # Acknowledgement flow
    # ------------------------------------------------------------------

    def acknowledge_assurance(self, *, ledger: Any) -> BreachState:
        """Durably acknowledge a reviewed breach through the assurance ledger."""
        from daecore.assurance.events import AssuranceEventType

        previous = self.current_state()
        projected = ledger.active_breach()
        if not previous.active and projected is None:
            return previous

        projected_issue = (
            str(projected["issue_key"])
            if projected is not None
            else "integrity.breach"
        )
        facts = {
            "active": previous.active,
            "kind": previous.kind,
            "stream": previous.stream,
            "row_index": previous.row_index,
            "detected_at": previous.detected_at,
            "projected_issue": projected_issue,
            "projected_sequence": (
                int(projected["last_event_sequence"])
                if projected is not None
                else 0
            ),
        }
        evidence_digest = hashlib.sha256(
            json.dumps(
                facts,
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
        ).hexdigest()
        acknowledgement_digest = hashlib.sha256(
            f"assurance-breach-acknowledgement:{evidence_digest}".encode()
        ).hexdigest()
        identity = acknowledgement_digest[:40]

        ledger.append(
            AssuranceEventType.BREACH_ACKNOWLEDGED,
            {
                "issue_key": projected_issue,
                "state": "acknowledged",
                "reason_code": "operator_reviewed",
                "evidence_digest": evidence_digest,
                "acknowledgement_digest": acknowledgement_digest,
            },
            correlation_id=f"BR-{identity}",
            event_id=f"BE-{identity}",
        )
        acknowledged = BreachState(
            active=False,
            kind=previous.kind,
            stream=previous.stream,
            row_index=previous.row_index,
            detected_at=previous.detected_at,
            acknowledged_at=format_time(utc_now()),
            acknowledged_reason="operator_reviewed",
        )
        if not self._persist_state(acknowledged):
            raise RuntimeError(
                "breach sentinel remains active after durable acknowledgement"
            )
        return acknowledged


class BreachRefusedError(RuntimeError):
    """Recall refused because a breach is active.

    Caller surfaces this as a structured doctor signal + operator-
    visible CLI error; clear breach state through the governed Doctor repair.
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
