"""Per-provider incident circuits for the classifier roles.

A provider incident is a countable provider-runtime failure of one role on
one execution provider: a batch that failed twice on a rebuilt session, or a
fault the provider cannot recover from. Two incidents inside a rolling
24-hour window open that provider's circuit for the role; the role serves
its next qualified tier meanwhile. An open circuit is recoverable: after a
30-minute wait one half-open campaign of 25 production-shaped batches runs
on the primary, all of which must pass to close the circuit; a failing
campaign reopens it with a doubled cooldown, and campaigns run at most once
an hour. Capacity refusals, input errors, cancellation, and planned
shutdown are not incidents.

A fallthrough is a rare, visible degradation, never an accepted operating
mode: degradation is recorded at the FIRST incident, not only when the
circuit opens, and cleared when the admitted primary serves a batch again
(``note_recovery``) or a campaign closes the circuit.

The window survives restarts: incidents and circuit state persist in
``~/.daecore/provider-circuits.json``, content-free (role, provider,
timestamps, one-line reasons). Several processes share one ledger (the
daemon's write classifier, a restamp or ingest in the CLI): every
transition reloads under a cross-process lock. This ledger is the sole
classifier-degradation authority; profile health derives its markers from
it without a second write. Batch admissions carry a generation, so an old
success cannot clear a newer incident or credit a different campaign.
"""
from __future__ import annotations

import contextlib
import datetime
import json
import math
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

from daecore import exception_text, paths
from daecore._atomic_file import atomic_write_bytes
from daecore._exclusive_lock import LockHeldError, acquire_exclusive
from daecore.inference.profile.contracts import ModelRole
from daecore.relay_support.diagnostics import stderr_note

FILENAME = 'provider-circuits.json'
_SCHEMA = 2

WINDOW_SECONDS = 24 * 3600.0
OPEN_AFTER_INCIDENTS = 2
HALF_OPEN_WAIT_SECONDS = 30 * 60.0
CAMPAIGN_BATCHES = 25
CAMPAIGN_INTERVAL_SECONDS = 3600.0
COOLDOWN_GROWTH = 2.0
COOLDOWN_CAP_SECONDS = 24 * 3600.0

CLOSED = 'closed'
OPEN = 'open'
HALF_OPEN = 'half-open'

USE_PRIMARY = 'primary'
USE_CAMPAIGN = 'campaign'
BLOCKED = 'blocked'


@dataclass
class _Circuit:
    incidents: list[float] = field(default_factory=list)
    reasons: list[str] = field(default_factory=list)
    opened_at: float | None = None
    cooldown_seconds: float = HALF_OPEN_WAIT_SECONDS
    last_campaign_at: float | None = None
    campaign_started_at: float | None = None
    campaign_passed: int = 0
    generation: int = 0
    degraded_at: float | None = None
    degraded_reason: str | None = None

    def prune(self, now: float) -> None:
        keep = [index for index, at in enumerate(self.incidents) if now - at <= WINDOW_SECONDS]
        self.incidents = [self.incidents[index] for index in keep]
        self.reasons = [self.reasons[index] for index in keep if index < len(self.reasons)]

    def state(self) -> str:
        if self.opened_at is None:
            return CLOSED
        return HALF_OPEN if self.campaign_started_at is not None else OPEN

    def payload(self) -> dict:
        return {
            'incidents': [round(at, 3) for at in self.incidents],
            'reasons': list(self.reasons),
            'opened_at': self.opened_at,
            'cooldown_seconds': self.cooldown_seconds,
            'last_campaign_at': self.last_campaign_at,
            'campaign_started_at': self.campaign_started_at,
            'campaign_passed': self.campaign_passed,
            'generation': self.generation,
            'degraded_at': self.degraded_at,
            'degraded_reason': self.degraded_reason,
        }

    @classmethod
    def from_payload(cls, payload: object) -> _Circuit:
        if not isinstance(payload, dict):
            raise ValueError('circuit entry is not an object')
        incidents = payload.get('incidents')
        reasons = payload.get('reasons')
        if not isinstance(incidents, list) or not all(isinstance(at, int | float) for at in incidents):
            raise ValueError('circuit incidents must be a list of timestamps')
        if not isinstance(reasons, list) or not all(isinstance(reason, str) for reason in reasons):
            raise ValueError('circuit reasons must be a list of strings')
        opened_at = payload.get('opened_at')
        cooldown = payload.get('cooldown_seconds')
        if opened_at is not None and not isinstance(opened_at, int | float):
            raise ValueError('circuit opened_at must be null or a timestamp')
        if not isinstance(cooldown, int | float) or cooldown <= 0:
            raise ValueError('circuit cooldown must be positive')
        campaign_started_at = payload.get('campaign_started_at')
        if campaign_started_at is not None and not isinstance(campaign_started_at, int | float):
            raise ValueError('circuit campaign_started_at must be null or a timestamp')
        last_campaign_at = payload.get('last_campaign_at')
        if last_campaign_at is not None and not isinstance(last_campaign_at, int | float):
            raise ValueError('circuit last_campaign_at must be null or a timestamp')
        passed = payload.get('campaign_passed')
        if isinstance(passed, bool) or not isinstance(passed, int) or passed < 0:
            raise ValueError('circuit campaign_passed must be a non-negative integer')
        generation = payload.get('generation')
        if isinstance(generation, bool) or not isinstance(generation, int) or generation < 0:
            raise ValueError('circuit generation must be a non-negative integer')
        degraded_at = payload.get('degraded_at')
        degraded_reason = payload.get('degraded_reason')
        if degraded_at is None:
            if degraded_reason is not None:
                raise ValueError('circuit degradation requires a timestamp')
        elif (
            isinstance(degraded_at, bool) or not isinstance(degraded_at, int | float)
            or not math.isfinite(degraded_at) or not isinstance(degraded_reason, str)
            or not degraded_reason
        ):
            raise ValueError('circuit degradation requires a finite timestamp and reason')
        return cls(
            incidents=[float(at) for at in incidents],
            reasons=list(reasons),
            opened_at=None if opened_at is None else float(opened_at),
            cooldown_seconds=float(cooldown),
            last_campaign_at=None if last_campaign_at is None else float(last_campaign_at),
            campaign_started_at=None if campaign_started_at is None else float(campaign_started_at),
            campaign_passed=passed,
            generation=generation,
            degraded_at=None if degraded_at is None else float(degraded_at),
            degraded_reason=degraded_reason,
        )


@dataclass(frozen=True)
class Decision:
    """Whether a role may run on a provider now, and why."""

    use: str  # USE_PRIMARY | USE_CAMPAIGN | BLOCKED
    state: str
    reason: str
    generation: int
    availability_epoch: int = 0


class ProviderCircuits:
    """The circuits of one installation, persisted under its home."""

    def __init__(self, home: Path | None = None, *, clock=time.time) -> None:
        self._home = (Path(home) if home is not None else paths.home()).resolve()
        self._clock = clock
        self._lock = threading.Lock()
        self._circuits: dict[str, _Circuit] | None = None
        self._signature: tuple[int, int] | None = None
        self._unavailable: dict[str, dict[str, str]] = {}
        self._availability_epochs: dict[str, int] = {}

    # --- persistence ---------------------------------------------------------

    def path(self) -> Path:
        return self._home / FILENAME

    @contextlib.contextmanager
    def _transaction(self):
        """One reload/mutate/publish operation; failed writes discard the memo."""
        with self._lock:
            stack = contextlib.ExitStack()
            deadline = time.monotonic() + 5.0
            while True:
                try:
                    stack.enter_context(acquire_exclusive(self.path().with_suffix('.json.lock')))
                    break
                except LockHeldError:
                    if time.monotonic() >= deadline:
                        raise
                    time.sleep(0.01)
            with stack:
                self._circuits = None
                self._signature = None
                try:
                    yield self._load_locked()
                except BaseException:
                    self._circuits = None
                    self._signature = None
                    raise

    def _load_locked(self) -> dict[str, _Circuit]:
        """The ledger as of now: the memo while the file is unchanged, a
        fresh parse the moment another process wrote it."""
        path = self.path()
        signature = _signature(path)
        if self._circuits is not None and signature == self._signature:
            return self._circuits
        circuits: dict[str, _Circuit] = {}
        try:
            payload = json.loads(path.read_text(encoding='utf-8'))
            if not isinstance(payload, dict) or payload.get('schema') != _SCHEMA:
                raise ValueError('unsupported provider-circuit schema')
            entries = payload.get('circuits')
            if not isinstance(entries, dict):
                raise ValueError('circuits must be an object')
            for key, entry in entries.items():
                circuits[str(key)] = _Circuit.from_payload(entry)
        except FileNotFoundError:
            pass
        except ValueError as exc:
            # A malformed ledger is not the serving truth; it is replaced by
            # the next transition and the loss is announced once.
            stderr_note(f'daecore: provider-circuit ledger at {path} ignored ({exc})')
        self._circuits = circuits
        self._signature = signature
        return circuits

    def note_unavailable(self, role: ModelRole, provider: str, error: Exception) -> str:
        """Expose a failed ledger operation without inventing a durable incident."""
        reason = f'provider-circuit ledger unavailable: {exception_text.reason(error)}'
        key = self._key(role, provider)
        with self._lock:
            self._availability_epochs[key] = self._availability_epochs.get(key, 0) + 1
            if self._unavailable.get(key, {}).get('reason') != reason:
                stderr_note(f'daecore: {reason}; classifier will use its CPU floor')
            self._unavailable[key] = {
                'reason': reason,
                'recorded_at': datetime.datetime.fromtimestamp(self._clock(), datetime.UTC).isoformat(),
            }
        return reason

    def _save_locked(self) -> None:
        assert self._circuits is not None
        payload = {
            'schema': _SCHEMA,
            'circuits': {key: circuit.payload() for key, circuit in sorted(self._circuits.items())},
        }
        path = self.path()
        path.parent.mkdir(parents=True, exist_ok=True)
        if not atomic_write_bytes(path, json.dumps(payload, indent=2, sort_keys=True).encode('utf-8')):
            raise OSError(f'could not persist provider circuits at {path}')
        self._signature = _signature(path)

    @staticmethod
    def _key(role: ModelRole, provider: str) -> str:
        return f'{role.value}:{provider}'

    # --- decisions -----------------------------------------------------------

    @staticmethod
    def _campaign_due(circuit: _Circuit | None, now: float) -> bool:
        return bool(
            circuit is not None and circuit.opened_at is not None
            and circuit.campaign_started_at is None
            and now - circuit.opened_at >= circuit.cooldown_seconds
            and (circuit.last_campaign_at is None or now - circuit.last_campaign_at >= CAMPAIGN_INTERVAL_SECONDS)
        )

    @staticmethod
    def _decision(circuit: _Circuit | None, now: float, availability_epoch: int = 0) -> Decision:
        if circuit is None:
            return Decision(USE_PRIMARY, CLOSED, 'no incidents', 0, availability_epoch)
        circuit.prune(now)
        if circuit.opened_at is None:
            return Decision(USE_PRIMARY, CLOSED, f'{len(circuit.incidents)} incident(s) in the window', circuit.generation, availability_epoch)
        if circuit.campaign_started_at is not None:
            return Decision(USE_CAMPAIGN, HALF_OPEN, f'half-open campaign, {circuit.campaign_passed}/{CAMPAIGN_BATCHES} passed', circuit.generation, availability_epoch)
        waited = now - circuit.opened_at
        if waited < circuit.cooldown_seconds:
            reason = f'circuit open for {int(circuit.cooldown_seconds - waited)} more seconds'
        elif circuit.last_campaign_at is not None and now - circuit.last_campaign_at < CAMPAIGN_INTERVAL_SECONDS:
            reason = 'at most one half-open campaign per hour'
        else:
            reason = 'half-open campaign due'
        return Decision(BLOCKED, OPEN, reason, circuit.generation, availability_epoch)

    def decide(self, role: ModelRole, provider: str) -> Decision:
        """Admit a batch; only opening the shared campaign requires a write."""
        key = self._key(role, provider)
        with self._lock:
            circuit = self._load_locked().get(key)
            now = self._clock()
            if not self._campaign_due(circuit, now):
                return self._decision(circuit, now, self._availability_epochs.get(key, 0))
        with self._transaction() as circuits:
            now = self._clock()
            circuit = circuits.get(key)
            if not self._campaign_due(circuit, now):
                return self._decision(circuit, now, self._availability_epochs.get(key, 0))
            assert circuit is not None
            circuit.campaign_started_at = now
            circuit.campaign_passed = 0
            circuit.last_campaign_at = now
            circuit.generation += 1
            self._save_locked()
            return self._decision(circuit, now, self._availability_epochs.get(key, 0))

    def note_incident(self, role: ModelRole, provider: str, reason: str) -> Decision:
        """Count one provider incident; open the circuit at the threshold.

        Every incident marks the role suspect (the role just fell through),
        so a single fallthrough is visible in health and Doctor; the circuit
        threshold decides only whether the primary may be retried at once.
        """
        now = self._clock()
        opened = False
        with self._transaction() as circuits:
            circuit = circuits.setdefault(self._key(role, provider), _Circuit())
            circuit.prune(now)
            circuit.incidents.append(now)
            circuit.reasons.append(reason[:200])
            circuit.generation += 1
            if circuit.campaign_started_at is not None:
                # A failure inside a campaign reopens with a longer cooldown.
                circuit.campaign_started_at = None
                circuit.campaign_passed = 0
                circuit.opened_at = now
                circuit.cooldown_seconds = min(COOLDOWN_CAP_SECONDS, circuit.cooldown_seconds * COOLDOWN_GROWTH)
                opened = True
            elif circuit.opened_at is None and len(circuit.incidents) >= OPEN_AFTER_INCIDENTS:
                circuit.opened_at = now
                circuit.cooldown_seconds = HALF_OPEN_WAIT_SECONDS
                opened = True
            circuit.degraded_at = now
            circuit.degraded_reason = (
                f'{provider} circuit open: ' if opened or circuit.opened_at is not None
                else f'{provider} fell through: '
            ) + (reason[:120] or 'provider failure')
            self._save_locked()
            self._unavailable.pop(self._key(role, provider), None)
            decision = Decision(
                BLOCKED if circuit.opened_at is not None else USE_PRIMARY,
                circuit.state(),
                f'{len(circuit.incidents)} incident(s) in the window',
                circuit.generation,
            )
        return decision

    def note_recovery(self, role: ModelRole, provider: str, *, admission: Decision) -> None:
        """The primary served a batch again outside a campaign: clear the marker.

        Incidents inside the window still count towards the circuit; only
        the visible degradation ends, because the role is back on its
        primary tier. A circuit that marked nothing costs one memo lookup,
        so the classifier hot path may call this per batch.
        """
        key = self._key(role, provider)
        with self._lock:
            circuit = self._load_locked().get(key)
            if (circuit is None or circuit.degraded_at is None) and key not in self._unavailable:
                return
        with self._transaction() as circuits:
            circuit = circuits.get(key)
            if (
                (circuit is not None and circuit.opened_at is not None)
                or admission.use != USE_PRIMARY
                or admission.generation != (circuit.generation if circuit else 0)
                or admission.availability_epoch != self._availability_epochs.get(key, 0)
            ):
                return
            if circuit is not None:
                circuit.degraded_at = None
                circuit.degraded_reason = None
            self._save_locked()
            self._unavailable.pop(key, None)

    def note_campaign_batch(
        self, role: ModelRole, provider: str, *, admission: Decision, passed: bool, reason: str = '',
    ) -> Decision:
        """Feed one half-open campaign batch; the circuit closes after enough passes."""
        if not passed:
            return self.note_incident(role, provider, reason or 'campaign batch failed')
        closed = False
        with self._transaction() as circuits:
            circuit = circuits.get(self._key(role, provider))
            if (
                circuit is None or circuit.campaign_started_at is None
                or admission.use != USE_CAMPAIGN or admission.generation != circuit.generation
                or admission.availability_epoch != self._availability_epochs.get(self._key(role, provider), 0)
            ):
                return self._decision(circuit, self._clock())
            circuit.campaign_passed += 1
            if circuit.campaign_passed >= CAMPAIGN_BATCHES:
                circuit.opened_at = None
                circuit.campaign_started_at = None
                circuit.campaign_passed = 0
                circuit.cooldown_seconds = HALF_OPEN_WAIT_SECONDS
                circuit.incidents.clear()
                circuit.reasons.clear()
                circuit.degraded_at = None
                circuit.degraded_reason = None
                circuit.generation += 1
                closed = True
            self._save_locked()
            self._unavailable.pop(self._key(role, provider), None)
            decision = Decision(
                USE_PRIMARY if closed else USE_CAMPAIGN,
                circuit.state(),
                'circuit closed after a clean campaign' if closed else f'{circuit.campaign_passed}/{CAMPAIGN_BATCHES} passed',
                circuit.generation,
            )
        return decision

    def snapshot_all(self) -> dict[str, dict]:
        now = self._clock()
        with self._lock:
            result = {}
            try:
                circuits = self._load_locked()
            except OSError as exc:
                circuits = {}
                result['ledger'] = {'state': 'unavailable', 'degradation': {
                    'reason': f'provider-circuit ledger unreadable: {exc}',
                    'recorded_at': datetime.datetime.fromtimestamp(now, datetime.UTC).isoformat(),
                }}
            for key, circuit in circuits.items():
                circuit.prune(now)
                if not circuit.incidents and circuit.opened_at is None and circuit.degraded_at is None:
                    continue
                result[key] = {
                    'state': circuit.state(),
                    'incidents_in_window': len(circuit.incidents),
                    'last_reason': circuit.reasons[-1] if circuit.reasons else None,
                    'cooldown_seconds': circuit.cooldown_seconds,
                    'campaign_passed': circuit.campaign_passed if circuit.campaign_started_at is not None else None,
                    'degradation': None if circuit.degraded_at is None else {
                        'reason': circuit.degraded_reason,
                        'recorded_at': datetime.datetime.fromtimestamp(circuit.degraded_at, datetime.UTC).isoformat(),
                    },
                }
            for key, marker in self._unavailable.items():
                result[key] = {**result.get(key, {}), 'state': 'unavailable', 'degradation': dict(marker)}
            return result

    def reset_for_tests(self) -> None:
        with self._lock:
            self._circuits = None
            self._signature = None
            self._unavailable.clear()
            self._availability_epochs.clear()


def _signature(path: Path) -> tuple[int, int] | None:
    try:
        stat = path.stat()
    except FileNotFoundError:
        return None
    return (int(stat.st_mtime_ns), int(stat.st_size))


_instances_lock = threading.Lock()
_instances: dict[Path, ProviderCircuits] = {}


def circuits_for(home: Path | None) -> ProviderCircuits:
    """The process-wide circuits of ``home`` (the active installation home
    when ``None``); one memoised instance per home, so a status read for one
    home never reports another's ledger."""
    key = (paths.home() if home is None else Path(home)).resolve()
    with _instances_lock:
        instance = _instances.get(key)
        if instance is None:
            instance = _instances[key] = ProviderCircuits(key)
        return instance


def default_circuits() -> ProviderCircuits:
    """The process-wide circuits of the active installation home."""
    return circuits_for(None)


def reset_provider_circuits_for_tests() -> None:
    with _instances_lock:
        _instances.clear()


__all__ = [
    'BLOCKED',
    'CAMPAIGN_BATCHES',
    'CLOSED',
    'Decision',
    'FILENAME',
    'HALF_OPEN',
    'OPEN',
    'ProviderCircuits',
    'USE_CAMPAIGN',
    'USE_PRIMARY',
    'circuits_for',
    'default_circuits',
    'reset_provider_circuits_for_tests',
]
