"""Breach detection + response model.

Owns the canonical answer to "is the canonical store tampered with?"
The four detection paths:

1. **Chain validation** — :func:`validate_chain` from
   :mod:`daecore.archon.chain` raises :class:`ChainBreakError` when a
   row's recorded ``row_hash`` diverges from the recomputed value.
2. **mtime drift** — canonical files mutated without a corresponding
   daemon write log (file changed on disk but no Archon decision row
   covers the change).
3. **Page checksum mismatch** — SQLCipher's ``PRAGMA cipher_integrity_check``
   reports a per-page HMAC failure on ``store.enc`` / ``meta.enc``.
4. **Schema validation** — on-disk schema version higher than the daemon
   knows (downgrade attempt) or table shape diverged from canon.

When any path flags a breach, the daemon enters a refuse-recall state.
``daecore breach acknowledge`` (TTY + sentence + flag pair gated by
:mod:`daecore.cli.archon_commands`) writes a chain_anchor_reset and
clears the state.

State is persisted in a plaintext sentinel file
``~/.daecore/.breach_active`` so the breach is operator-visible even
when the encrypted store cannot be opened (the breach itself is the
operationally-loud event; no secrets stored in the sentinel).
"""
from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Protocol

from daecore.archon.chain import (
    ChainBreakError,
    ChainRow,
    read_global_chain,
    read_project_chain,
    validate_chain,
)
from daecore.memory.schema import format_time, utc_now

logger = logging.getLogger(__name__)

BREACH_SENTINEL_FILENAME = '.breach_active'
"""Plaintext sentinel file under ``~/.daecore/``.

Existence + payload signals an active breach. Plaintext (not encrypted)
because the breach itself is loud and operator-visible; the sentinel's
purpose is to survive the encrypted-store being unreadable. No secrets
stored.
"""


class BreachKind(str):
    CHAIN_BREAK = 'chain_break'
    MTIME_DRIFT = 'mtime_drift'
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


@dataclass
class _BreachWatcherState:
    """Mutable in-memory bookkeeping for the watcher.

    Persists ``last_known_mtime`` per canonical file path so the watcher
    can detect out-of-band mutations. Daemon writes update this state
    after a successful write; mtime changes that didn't go through the
    daemon trigger the mtime-drift breach.
    """

    last_known_mtimes: dict[str, float] = field(default_factory=dict)


class _PageIntegrityChecker(Protocol):
    """Subset of :mod:`storage.encrypted` used by the page-checksum probe."""

    def __call__(self, conn: Any) -> bool: ...


class BreachWatcher:
    """Holds the canonical breach state + dispatches detection.

    Stateless wrt persistence (the sentinel file is the durable artifact).
    Holds a transient in-memory ``_BreachWatcherState`` for mtime bookkeeping.
    """

    def __init__(self, home: Path | str):
        self.home = Path(home)
        self.sentinel_path = self.home / BREACH_SENTINEL_FILENAME
        self._state = _BreachWatcherState()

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
            # The whole point of the sentinel is to fail visible; we
            # don't risk silently unblocking recall when the operator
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

    # ------------------------------------------------------------------
    # Detection — chain validation
    # ------------------------------------------------------------------

    def check_global_chain(self, meta_store: Any) -> BreachState:
        """Validate the global chain; raise to breach state on break."""
        rows = read_global_chain(meta_store)
        return self._check_chain(rows, stream='archon_global')

    def check_project_chain(
        self, backend: Any, *, project_id: str
    ) -> BreachState:
        """Validate one project's chain; raise to breach state on break."""
        rows = read_project_chain(backend)
        stream = f'archon_per_project:{project_id}'
        return self._check_chain(rows, stream=stream)

    def _check_chain(
        self, rows: list[ChainRow], *, stream: str,
    ) -> BreachState:
        try:
            validate_chain(rows, stream=stream)
        except ChainBreakError as exc:
            new_state = BreachState(
                active=True,
                kind=BreachKind.CHAIN_BREAK,
                stream=exc.stream,
                row_index=exc.row_index,
                detected_at=format_time(utc_now()),
                expected=exc.expected,
                actual=exc.actual,
                detail=str(exc),
            )
            self._persist_state(new_state)
            return new_state
        return self.current_state()

    # ------------------------------------------------------------------
    # Detection — mtime drift
    # ------------------------------------------------------------------

    def baseline_mtime(self, path: Path | str) -> None:
        """Record the current mtime of ``path`` as the last-known-good baseline.

        Daemon calls this after every legitimate write so subsequent
        mtime changes that did NOT route through the daemon trigger the
        drift breach.
        """
        p = Path(path)
        if p.exists():
            self._state.last_known_mtimes[str(p)] = p.stat().st_mtime

    def check_mtime_drift(self, paths: list[Path | str]) -> BreachState:
        """Compare current mtimes against last-known-good baselines."""
        drifted: list[str] = []
        for raw in paths:
            p = Path(raw)
            if not p.exists():
                continue
            key = str(p)
            current = p.stat().st_mtime
            baseline = self._state.last_known_mtimes.get(key)
            if baseline is None:
                self._state.last_known_mtimes[key] = current
                continue
            if current > baseline:
                drifted.append(key)
        if drifted:
            new_state = BreachState(
                active=True,
                kind=BreachKind.MTIME_DRIFT,
                affected_paths=tuple(drifted),
                detected_at=format_time(utc_now()),
                detail=(
                    f'{len(drifted)} canonical file(s) mutated outside the '
                    f'daemon write log'
                ),
            )
            self._persist_state(new_state)
            return new_state
        return self.current_state()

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
            f'Operator must run `daecore breach acknowledge` to clear.',
            state=state,
        )

    # ------------------------------------------------------------------
    # Acknowledgement flow
    # ------------------------------------------------------------------

    def acknowledge(
        self,
        *,
        reason: str,
        meta_store: Any | None = None,
        decision_log: Any | None = None,
    ) -> BreachState:
        """Clear the breach sentinel after operator-confirmed acknowledgement.

        The TTY+sentence+flag-pair UX gate lives in the CLI; this
        method persists the state transition AND writes durable audit
        records when the caller supplies them:

          - ``decision_log.record(breach_acknowledge decision)`` — an
            immutable audit row in the cross-project decision log;
          - ``meta_store.append_chain_anchor(...)`` — a
            ``chain_anchor_reset`` record legitimizing the new segment.

        Both writes happen BEFORE the sentinel is cleared so a crash
        between them cannot leave the recall gate open with no audit
        trail. Callers that pass ``meta_store=None`` and
        ``decision_log=None`` get the legacy clear-only behaviour for
        backward compatibility with test fixtures; production callers
        (``daecore breach acknowledge``) MUST pass both.

        Idempotency: ``decision_id`` and ``anchor_id`` are derived
        deterministically from the breach state + operator reason. A
        retry after a mid-sequence crash (e.g., ``append_chain_anchor``
        raised after ``decision_log.record`` succeeded) converges
        rather than wedging — the decision write is dropped via
        ``allow_idempotent=True`` and the anchor write swallows the
        sqlite ``IntegrityError`` on duplicate ``anchor_id``. A
        differently-worded reason produces fresh ids and an audit row.
        """
        if not reason or not reason.strip():
            raise ValueError(
                'acknowledge: reason must be a non-empty string; the '
                'operator must record WHY the breach was acknowledged.'
            )
        previous = self.current_state()
        if not previous.active:
            return previous
        ack_state = BreachState(
            active=False,
            kind=previous.kind,
            stream=previous.stream,
            row_index=previous.row_index,
            detected_at=previous.detected_at,
            expected=previous.expected,
            actual=previous.actual,
            affected_paths=previous.affected_paths,
            detail=previous.detail,
            acknowledged_at=format_time(utc_now()),
            acknowledged_reason=reason.strip(),
        )
        # Deterministic identifiers for crash-recovery idempotency.
        import uuid as _uuid_mod
        _ack_seed = (
            f'breach_ack|{reason.strip()}|{previous.detected_at}|'
            f'{previous.kind}|{previous.stream}|{previous.row_index}'
        )
        _DECISION_NAMESPACE = _uuid_mod.UUID('5f0eb6c4-9e3d-4a18-8e2c-4b9d6b0a2b15')
        _ANCHOR_NAMESPACE = _uuid_mod.UUID('a2c8d1f3-4b6e-4759-9e1b-7c0a3d5f8e21')
        _decision_uuid = _uuid_mod.uuid5(_DECISION_NAMESPACE, _ack_seed)
        _anchor_uuid = _uuid_mod.uuid5(_ANCHOR_NAMESPACE, _ack_seed)
        if decision_log is not None:
            from daecore.archon.decisions import ArchonAction, make_decision
            decision = make_decision(
                action=ArchonAction.BREACH_ACKNOWLEDGE,
                rationale=reason.strip(),
                target={
                    'breach_kind': previous.kind,
                    'breach_stream': previous.stream,
                    'breach_row_index': previous.row_index,
                    'detected_at': previous.detected_at,
                    'affected_paths': list(previous.affected_paths),
                },
                severity='warn',
                outcome='success',
                decision_id=f'AD-{_decision_uuid}',
            )
            decision_log.record(decision, allow_idempotent=True)
        if meta_store is not None:
            new_segment_id = f'seg-{_anchor_uuid}'
            prev_segment_id = previous.stream or None
            try:
                meta_store.append_chain_anchor(
                    anchor_id=f'anchor-{_anchor_uuid}',
                    reason=f'breach_acknowledge: {reason.strip()}',
                    new_segment_id=new_segment_id,
                    prev_segment_id=prev_segment_id,
                    operator_note=(
                        f'kind={previous.kind!r} '
                        f'detected_at={previous.detected_at} '
                        f'detail={previous.detail!r}'
                    ),
                )
            except Exception as exc:  # noqa: BLE001 — idempotent retry
                # Treat duplicate anchor_id as idempotent (operator
                # retried after a partial-failure crash). Any other
                # sqlite error propagates so the operator sees it.
                #
                # Production uses sqlcipher3 whose ``IntegrityError`` is
                # a distinct class from ``sqlite3.IntegrityError`` — a
                # plain isinstance check against ``sqlite3`` would miss
                # the duplicate-anchor case and re-raise. Match by class
                # name + the anchor_id substring so the catch covers
                # both drivers.
                is_integrity_error = (
                    type(exc).__name__ == 'IntegrityError'
                )
                if is_integrity_error and 'anchor_id' in str(exc):
                    pass
                else:
                    raise
        if not self._persist_state(ack_state):
            raise RuntimeError(
                'breach sentinel still active after acknowledge; retry once '
                'the concurrent reader releases the sentinel file'
            )
        return ack_state


class BreachRefusedError(RuntimeError):
    """Recall refused because a breach is active.

    Caller surfaces this as a structured doctor signal + operator-
    visible CLI error; clear breach state via :meth:`BreachWatcher.acknowledge`.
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
