"""One live capacity, admission and footprint owner for device and host memory."""
from __future__ import annotations

import hashlib
import os
import time
import uuid
from collections.abc import Mapping
from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import psutil

from daecore import envconf, file_probe
from daecore.inference.device_memory import (
    DeviceMemory,
    device_memory,
    diagnose_allocation,
    private_resident_bytes,
)
from daecore.inference.execution import MODEL_SCHEDULER, record_failure
from daecore.inference.failures import (
    INPUT,
    NON_RETRYABLE,
    QUEUE,
    AcceleratorError,
    FailureEvidence,
    classify_fault,
    diagnosed_failure,
    native_failure,
)
from daecore.inference.hardware import CPU_PROVIDER
from daecore.inference.word_table import bytes_in_file

_MIB = 1024 * 1024
_WINDOW_NS = 60 * 1_000_000_000
_MAX_PEAKS = 4096
_MAX_ESTIMATES = 128
# Beside a graph, these files are not weights: tokenizers, notes and locks.
_NOT_WEIGHTS = {'.json', '.txt', '.md', '.lock'}
_UNSET = object()
_GPU_RESERVE_MB: int | None = None


def pin_gpu_reserve_mb(value: int | None) -> None:
    """Pin the reserve for this process; None resets an isolated test process."""
    global _GPU_RESERVE_MB
    if value is None:
        _GPU_RESERVE_MB = None
        return
    if type(value) is not int or value < 0:
        raise ValueError('GPU reserve must be a non-negative integer in MiB')
    if _GPU_RESERVE_MB is not None and _GPU_RESERVE_MB != value:
        raise RuntimeError(
            "resources.gpu_reserve_mb changed after startup; retry the command or run 'daecore restart'"
        )
    _GPU_RESERVE_MB = value


def gpu_reserve_mb() -> int:
    """The process-pinned value handed to accelerator and probe children."""
    return _GPU_RESERVE_MB if _GPU_RESERVE_MB is not None else 0


def reserve_bytes(provider: str) -> int:
    """Additional operator headroom beyond observed external use; zero adds none."""
    if provider != CPU_PROVIDER:
        return gpu_reserve_mb() * _MIB
    name = 'DAECORE_RAM_RESERVE_MB'
    try:
        return max(0, int(envconf.get(name) or 0)) * _MIB
    except (TypeError, ValueError):
        return 0


@dataclass(frozen=True)
class Capacity:
    provider: str
    adapter: str | None
    total_bytes: int | None
    external_now_bytes: int | None
    external_peak_bytes: int | None
    daecore_bytes: int
    reserve_bytes: int
    limit_bytes: int | None
    available_bytes: int | None
    process_available_bytes: int | None
    attribution: str
    observed_at_ns: int
    resident_bytes: int = 0
    sources: tuple[str, ...] = ()

    @property
    def known(self):
        return self.available_bytes is not None

    @property
    def pressure(self):
        return not self.known or self.available_bytes <= 0

    def admit(self, required_bytes: int, *, rows: int = 1, operation='batch admission'):
        """Unknown capacity replans to one row; it never refuses that attempt."""
        payload = asdict(self)
        payload.update(required_bytes=required_bytes, rows=rows, operation=operation,
                       capacity_unknown=not self.known,
                       pressure=self.pressure or self.available_bytes is not None and self.available_bytes < required_bytes)
        payload = MEMORY_BUDGET.record_admission(payload)
        MODEL_SCHEDULER.record_memory(payload)
        evidence = FailureEvidence(stage='admission', scope='request', observed_at_ns=self.observed_at_ns,
                                   sources=FailureEvidence.bounded_sources(self.sources),
                                   available_bytes=self.available_bytes,
                                   required_bytes=required_bytes, rows=rows)
        if not self.known:
            if rows > 1:
                raise AcceleratorError('gpu_capacity_unknown', provider=self.provider, operation=operation, evidence=evidence)
        elif required_bytes > self.available_bytes:
            raise AcceleratorError('gpu_memory_insufficient', provider=self.provider, operation=operation,
                                   detail=f'Available budget: {self.available_bytes} bytes; required: {required_bytes} bytes.',
                                   evidence=evidence)


def artifact_bytes(path: str | Path) -> int | None:
    """Bytes of a staged model with its external tensor files. Opens none of them."""
    if path is None:
        return None
    path = Path(path)
    try:
        files = _model_files(path) if file_probe.path_exists(path) else []
        return sum(file.stat().st_size for file in files) if files else None
    except OSError:
        return None


def _model_files(path: Path) -> list[Path]:
    """A graph with the tensor files beside it, or all of a folder. Another graph beside this one is another model."""
    folder = file_probe.path_is_dir(path)
    others = sorted(file for file in file_probe.path_rglob(path if folder else path.parent, '*')
                    if file != path and file_probe.path_is_file(file) and file.suffix.lower() not in _NOT_WEIGHTS
                    and (folder or file.suffix.lower() != '.onnx'))
    return others if folder else [path, *others]


def _names_device(reading, provider) -> bool:
    if not isinstance(reading, DeviceMemory) or reading.provider != provider:
        return False
    return isinstance(reading.adapter, str) and reading.adapter != ''


def _is_whole(reading, provider) -> bool:
    """Whether a reading names a device of this provider and all its numbers make sense."""
    if not _names_device(reading, provider):
        return False
    counts = (reading.total_bytes, reading.device_used_bytes, reading.process_used_bytes, reading.process_budget_bytes)
    if any(count is not None and (type(count) is not int or count < 0) for count in counts):
        return False
    return max(1, reading.device_used_bytes or 0) <= (reading.total_bytes or 0)


def _attribution(reading, device, now) -> str:
    """How far this reading explains who holds the device's memory."""
    if reading.device_used_bytes is None:
        return 'unknown' if reading.process_budget_bytes is None else 'process-budget-only'
    if now < device['unknown_until']:
        return 'history-incomplete'
    if reading.process_used_bytes is None:
        return 'aggregate-conservative'
    unmeasured = any(row['used'] is None for row in device['owners'].values())
    return 'partial-process-reports' if unmeasured else 'reported-processes'


def _unmeasured(peak):
    """Owners a peak sample charged as outside use; a two-field sample names none."""
    return peak[2] if len(peak) > 2 else ()


def _replaces(sample, earlier) -> bool:
    """Whether an earlier sample can go: it is no larger, and this one cannot stop counting before it."""
    return earlier[1] <= sample[1] and set(_unmeasured(sample)).issubset(_unmeasured(earlier))


def _outside_peak(device, external, now) -> int:
    """Add this sample of outside use, and return the most the window has seen.

    Daecore processes that could not be measured, as on macOS, count as outside use. The sample names them, so that it
    stops counting once one exits.
    """
    unmeasured = sorted(name for name, row in device['owners'].items() if row['used'] is None)
    sample, peaks = [now, external, unmeasured] if unmeasured else [now, external], device['peaks']
    while peaks and _replaces(sample, peaks[-1]):
        peaks.pop()
    peaks.append(sample)
    if len(peaks) > _MAX_PEAKS:
        lost = peaks.pop(0)
        device['unknown_until'] = max(device['unknown_until'], lost[0] + _WINDOW_NS)
    return max(sample[1] for sample in peaks)


def _process_room(reading, reserve) -> int | None:
    """What the system still grants this process, when it says so."""
    if reading.process_budget_bytes is None or reading.process_used_bytes is None:
        return None
    return max(0, reading.process_budget_bytes - reading.process_used_bytes - reserve)


def _growth(provider, before, after) -> int | None:
    """What this process took between two readings of one device; None when they cannot be compared."""
    if not isinstance(before, DeviceMemory) or None in (before.process_used_bytes, after.process_used_bytes):
        return None
    if (before.provider, before.adapter) != (provider, after.adapter) or before.observed_at_ns > after.observed_at_ns:
        return None
    return after.process_used_bytes - before.process_used_bytes


def _cost(prior, growth, fallback, at_construction) -> dict:
    """What a session holds now, and what building it cost.

    Admission learns that second figure once it was measured; the batch planner then sizes each batch to the live budget,
    so the peak later batches reach is not reserved.
    """
    measured, construction = growth is not None, prior.get('construction')
    size = max(0, prior.get('bytes', 0) + growth) if measured else fallback
    if at_construction:
        construction = size if measured else None
    return {'bytes': size or 0, 'construction': construction, 'measured': measured}


class _Journal:
    """The record all Daecore processes share, as one of them edits it now. Processes that ended are left out."""

    def __init__(self, state, identity, now):
        self.state, self.identity, self.now = state, identity, now
        self._name = f'{identity[0]}:{identity[1]}'
        self.prune()

    @staticmethod
    def domain(provider) -> str:
        return 'ram:' if provider == CPU_PROVIDER else 'vram:'

    def prune(self) -> None:
        from daecore.lifecycle_gate import process_owner_alive

        known = {tuple(self.identity): True}

        def alive(row):
            person = tuple(row['identity'])
            if person not in known:
                known[person] = process_owner_alive(person[0], person[1])
            return known[person]

        for key, device in list(self.state['devices'].items()):
            self._prune_owners(key, device['owners'], alive)
            self._prune_peaks(device)
            if not device['owners'] and not device['peaks']:
                del self.state['devices'][key]
        self._prune_estimates(alive)

    def _prune_owners(self, key, owners, alive) -> None:
        measures_others = key.startswith('ram:') and _probing()
        for name, row in list(owners.items()):
            living, person = alive(row), tuple(row['identity'])
            if living is False:
                del owners[name]
            elif living is None:
                row['used'] = None
            elif measures_others and person != tuple(self.identity):
                row['used'] = _private_bytes(person[0])

    def _prune_peaks(self, device) -> None:
        if any(sample[0] > self.now for sample in device['peaks']):
            device['unknown_until'] = 0  # monotonic clock restarted with the host
        device['peaks'] = [sample for sample in device['peaks'] if self.now - _WINDOW_NS < sample[0] <= self.now
                           and set(_unmeasured(sample)).issubset(device['owners'])]

    def _prune_estimates(self, alive) -> None:
        estimates = self.state['estimates']
        for key in [key for key, row in estimates.items() if alive(row) is False]:
            del estimates[key]
        while len(estimates) > _MAX_ESTIMATES:
            del estimates[min(estimates, key=lambda key: estimates[key]['at'])]

    def observe(self, provider, reading, session) -> Capacity:
        """What this reading leaves for Daecore. ``session`` names the model whose own memory the answer reports."""
        reserve = reserve_bytes(provider)
        if not _is_whole(reading, provider):
            self._withdraw_own_use(provider)
            return Capacity(provider, None, None, None, None, 0, reserve, None, None, None, 'unknown', self.now)
        device = self.state['devices'].setdefault(self.domain(provider) + reading.adapter,
                                                  {'owners': {}, 'peaks': [], 'unknown_until': 0})
        device['total'] = reading.total_bytes
        owner = device['owners'].setdefault(
            self._name, {'identity': self.identity, 'used': None, 'models': {}, 'observed': 0})
        if reading.observed_at_ns < owner['observed']:
            return Capacity(provider, reading.adapter, reading.total_bytes, None, None, 0, reserve,
                            None, None, None, 'stale-observation', reading.observed_at_ns)
        owner['used'], owner['observed'] = reading.process_used_bytes, reading.observed_at_ns
        return self._capacity(reading, device, reserve, owner['models'].get(session, {}).get('bytes', 0))

    def _withdraw_own_use(self, provider) -> None:
        for key, device in self.state['devices'].items():
            if key.startswith(self.domain(provider)) and self._name in device['owners']:
                device['owners'][self._name]['used'] = None

    def _capacity(self, reading, device, reserve, resident) -> Capacity:
        own = sum(row['used'] or 0 for row in device['owners'].values())
        external = peak = limit = available = None
        if reading.device_used_bytes is not None:
            external = max(0, reading.device_used_bytes - own)
            peak = _outside_peak(device, external, self.now)
            limit = max(0, reading.total_bytes - peak - reserve)
            available = max(0, limit - own) if self.now >= device['unknown_until'] else None
        room = _process_room(reading, reserve)
        if available is not None and room is not None:
            available = min(available, room)
        return Capacity(reading.provider, reading.adapter, reading.total_bytes, external, peak, own, reserve,
                        limit, available, room, _attribution(reading, device, self.now), reading.observed_at_ns,
                        resident, tuple(reading.sources))

    def own_models(self, provider, adapter) -> dict:
        return self.state['devices'][self.domain(provider) + adapter]['owners'][self._name]['models']

    def learn(self, provider, adapter, model, cost) -> None:
        self.state['estimates'][f'{self.domain(provider)}{adapter}:{provider}:{model}:{self._name}'] = {
            'bytes': cost, 'at': self.now, 'identity': self.identity}

    def forget(self, session) -> None:
        for device in self.state['devices'].values():
            if self._name in device['owners']:
                device['owners'][self._name]['models'].pop(session, None)

    def learned(self, provider, adapter, model) -> int | None:
        prefix = f'{self.domain(provider)}{adapter}:{provider}:{model}:'
        return max((row['bytes'] for key, row in self.state['estimates'].items() if key.startswith(prefix)), default=None)


def _probing() -> bool:
    return str(envconf.get('DAECORE_RESIDENCY_PROBE')).strip().lower() != 'off'


def _private_bytes(pid) -> int | None:
    try:
        return private_resident_bytes(pid)
    except (psutil.Error, AttributeError):
        return None


class MemoryBudget:
    """Shared observations, written only by an executor holding the native lease."""

    def __init__(self, *, clock=time.perf_counter_ns, probe=None):
        self.clock = clock
        self.probe = probe
        self._cached = None

    def _state(self):
        from daecore.inference._memory_state import MemoryState
        from daecore.lifecycle_gate import lifecycle_control_dir, process_start_mark

        key = (os.getpid(), *(os.environ.get(name) for name in (
            'LOCALAPPDATA', 'XDG_RUNTIME_DIR', 'XDG_STATE_HOME', 'HOME', 'USERPROFILE',
            'DAECORE_HOME',
        )))
        if self._cached is None or self._cached[0] != key:
            self._cached = (key, MemoryState(lifecycle_control_dir()), [os.getpid(), process_start_mark(psutil.Process())])
        return self._cached[1], self._cached[2]

    def reading(self, provider):
        if not _probing():
            return None
        return self.probe(provider) if self.probe is not None else device_memory(provider, max_age_seconds=0)

    @contextmanager
    def _journal(self):
        """The shared record, saved again unless the edit fails. The caller holds the model queue."""
        store, identity = self._state()
        journal = _Journal(store.read(), identity, self.clock())
        yield journal
        store.write(journal.state)

    def observe(self, provider, *, reading=_UNSET, model=None):
        with MODEL_SCHEDULER.hold(provider=provider, operation='memory observation'):
            if reading is _UNSET:
                reading = self.reading(provider)
            with self._journal() as journal:
                return journal.observe(provider, reading, model)

    def publish(self, provider, before, after, *, session, model, fallback, at_construction=False):
        with MODEL_SCHEDULER.hold(provider=provider, operation='memory publication'), self._journal() as journal:
            result = journal.observe(provider, after, session)
            if result.adapter is not None and result.attribution != 'stale-observation':
                models = journal.own_models(provider, after.adapter)
                cost = _cost(models.get(session, {}), _growth(provider, before, after), fallback, at_construction)
                models[session] = {'model': model, **cost}
                if cost['construction'] is not None:
                    journal.learn(provider, after.adapter, model, cost['construction'])
            journal.prune()
            return result

    def release(self, session):
        with MODEL_SCHEDULER.hold(operation='memory release', background_timeout=None), self._journal() as journal:
            journal.forget(session)

    def estimate(self, provider, artifact, *, adapter=None, fallback=None, lead=None):
        """The largest learned cost of building this model's session on one device, else what it loads of its files.

        ``lead`` is the device the session runs on, when ``provider`` is only the host's share of it.
        """
        if artifact is None:
            return fallback
        learned = self.learned_estimate(provider, artifact, adapter=adapter)
        if learned is not None:
            return learned
        staged = artifact_bytes(artifact)
        return fallback if staged is None else staged - bytes_in_file(Path(artifact), lead or provider)

    def learned_estimate(self, provider, artifact, *, adapter):
        """The largest cost measured building this model's session on one device; None until one is."""
        if artifact is None or adapter is None:
            return None
        model = model_identity(artifact)
        with MODEL_SCHEDULER.hold(provider=provider, operation='memory estimate'), self._journal() as journal:
            return journal.learned(provider, adapter, model)

    def record_admission(self, payload):
        with MODEL_SCHEDULER.hold(provider=payload['provider'], operation='admission telemetry'):
            store, identity = self._state()
            return store.record_admission(dict(payload, executor=identity))

    def admissions(self):
        """The last 128 admission receipts, retained even if a caller disappears."""
        with MODEL_SCHEDULER.hold(operation='admission diagnostics'):
            store, _identity = self._state()
            return store.admissions()

    def snapshot(self):
        with MODEL_SCHEDULER.hold(operation='memory diagnostics'), self._journal() as journal:
            return journal.state


def model_identity(path):
    path = Path(path)
    try:
        files = _model_files(path) if file_probe.path_exists(path) else []
        identity = '|'.join(f'{file.resolve()}:{file.stat().st_size}:{file.stat().st_mtime_ns}' for file in files)
    except OSError:
        identity = ''
    return hashlib.sha256((identity or str(path.absolute())).encode()).hexdigest()


MEMORY_BUDGET = MemoryBudget()


def recorded_gpu_use(identities) -> dict | None:
    """GPU memory these processes last recorded holding, or None when they hold none. Does not wait for the model queue.

    Every model process records its use after it opens a model and after each batch, so an idle one's figure stays
    current. Only Windows tells it; elsewhere ``used_bytes`` is None. ``identities`` are ``(pid, process_start_mark)``.
    """
    from daecore.inference._memory_state import read_journal
    from daecore.lifecycle_gate import lifecycle_control_dir

    state = read_journal(lifecycle_control_dir()) or {'devices': {}}
    wanted = {tuple(identity) for identity in identities}
    held = [(device.get('total'), row['used']) for key, device in state['devices'].items() if key.startswith('vram:')
            for row in device['owners'].values() if tuple(row['identity']) in wanted]
    if not held:
        return None
    totals, used = {total for total, _ in held}, [amount for _, amount in held]
    return {'used_bytes': None if None in used else sum(used), 'total_bytes': totals.pop() if len(totals) == 1 else None}


def _shape(feeds) -> tuple[int, int]:
    """Rows and padded tokens of a batch. One of each when the inputs do not say."""
    ids = feeds.get('input_ids') if isinstance(feeds, Mapping) else None
    return ids.shape if getattr(ids, 'ndim', None) == 2 else (1, 1)


@dataclass(frozen=True)
class _Step:
    """One guarded use of a model, as its failure reports it."""

    stage: str
    required: int | None
    rows: int | None = None
    tokens: int | None = None
    arena: int | None = None


def _fault_of(action) -> Exception | None:
    try:
        action()
    except Exception as exc:  # noqa: BLE001 - the caller weighs it against the other faults of the same clean-up
        return exc
    return None


def _ends_worker(fault) -> bool:
    return isinstance(fault, AcceleratorError) and fault.worker_invalid


class ModelMemory:
    """Allocation deltas and final admission at one session's executing boundary."""

    def __init__(self, provider, artifact, *, owner=MEMORY_BUDGET):
        self.provider, self.owner = provider, owner
        self.identity = uuid.uuid4().hex
        self.model = model_identity(artifact) if artifact is not None else self.identity
        self.artifact = Path(artifact) if artifact is not None else None
        self.fallback = owner.estimate(provider, artifact)
        self.pressure = False
        self.arena_limit_bytes = None

    @property
    def providers(self):
        return (self.provider,) if self.provider == CPU_PROVIDER else (self.provider, CPU_PROVIDER)

    @contextmanager
    def construction(self, *, workspace_bytes=0):
        before = {provider: self.owner.reading(provider) for provider in self.providers}
        primary = None
        measured = False
        for provider, reading in before.items():
            learned = self.owner.learned_estimate(provider, self.artifact, adapter=reading.adapter if reading else None)
            size = self.fallback if learned is None else learned
            capacity = self.owner.observe(provider, reading=reading)
            if size is None:
                capacity = replace(capacity, available_bytes=None, attribution='artifact-unknown')
            capacity.admit((size or 0) + (workspace_bytes if provider == self.provider else 0), operation='session construction')
            if provider == self.provider:
                measured = learned is not None
                primary = replace(capacity, resident_bytes=size or 0,
                                  available_bytes=None if capacity.available_bytes is None else max(0, capacity.available_bytes - (size or 0)))
        # A staged size can understate what building the session costs on the
        # device, so a refusal records its requirement only once an earlier
        # construction measured that cost.
        with self._operation(before, primary, _Step('construction', workspace_bytes if measured else None)):
            yield primary

    def capacity(self):
        return self.owner.observe(self.provider, model=self.identity)

    @contextmanager
    def batch(self, plan, feeds):
        before = {provider: self.owner.reading(provider) for provider in self.providers}
        rows, tokens = _shape(feeds)
        required = 0 if plan is None else plan.geometry.batch_bytes(rows, tokens)
        step = _Step('execution', required, rows, tokens, self.arena_limit_bytes)
        with self._operation(before, self._admit_batch(plan, before, step), step):
            yield

    def _admit_batch(self, plan, before, step) -> Capacity:
        """Refuse a batch that does not fit, and return what the model's own device has left."""
        self.pressure = False
        primary = None
        for provider, reading in before.items():
            capacity = self.owner.observe(provider, reading=reading, model=self.identity)
            leads = provider == self.provider
            if leads:
                primary = capacity
            self.pressure = (self.pressure or capacity.pressure
                             or capacity.available_bytes < (step.required if leads else 0))
            if leads and plan is not None:
                plan.observe_budget(capacity)
                plan.require_capacity(step.rows, step.tokens, capacity)
            else:
                capacity.admit(0, rows=step.rows)
        return primary

    @contextmanager
    def _operation(self, before, capacity, step):
        """Finish allocation accounting, then publish exactly one causal failure."""
        original = None
        try:
            yield
        except BaseException as exc:  # noqa: BLE001 - retain cancellation while cleanup runs
            original = exc
        failure = original
        if isinstance(original, Exception):
            failure = self._native_error(original, capacity, step)
        diagnostic = self._finish(before, failed=original is not None, construction=step.stage == 'construction')
        failure = self._to_raise(failure, original, diagnostic, step.stage)
        if failure is original:
            if failure is not None:
                raise failure
            return
        raise failure from original

    def _to_raise(self, failure, original, diagnostic, stage):
        """The one failure to report: the work's own, unless its clean-up found the worker unusable."""
        if original is None:
            return diagnostic
        if isinstance(original, Exception) and _ends_worker(diagnostic):
            return diagnosed_failure(native_failure(failure, provider=self.provider, operation=stage), diagnostic)
        return failure

    def _native_error(self, exc, capacity, step):
        if isinstance(exc, AcceleratorError) or classify_fault(exc) in {INPUT, QUEUE, NON_RETRYABLE}:
            return exc
        evidence = FailureEvidence(stage=step.stage, session_id=self.identity, model_identity=self.model,
                                   observed_at_ns=capacity.observed_at_ns if capacity else None,
                                   sources=FailureEvidence.bounded_sources(capacity.sources) if capacity else (),
                                   available_bytes=capacity.available_bytes if capacity else None,
                                   required_bytes=step.required, rows=step.rows, tokens=step.tokens,
                                   arena_limit_bytes=step.arena)
        fault = diagnose_allocation(native_failure(exc, provider=self.provider, operation=step.stage, evidence=evidence))
        if capacity is None or not capacity.known:
            record_failure(fault)
        return fault

    def _finish(self, before, *, failed, construction=False):
        """Account for what the work left behind. Returns the fault to report, if the accounting had one."""
        abandoned = construction and failed
        faults = [_fault_of(lambda: self._account(before, abandoned=abandoned, construction=construction))]
        if abandoned:
            faults.append(_fault_of(lambda: self.owner.release(self.identity)))
        faults = [fault for fault in faults if fault is not None]
        # The first one counts, unless only a later one says that the worker cannot go on.
        return next((fault for fault in faults if _ends_worker(fault)), faults[0] if faults else None)

    def _account(self, before, *, abandoned, construction) -> None:
        for provider in self.providers:
            after = self.owner.reading(provider)
            if abandoned:
                self.owner.observe(provider, reading=after)
            else:
                self.owner.publish(provider, before[provider], after, session=self.identity,
                                   model=self.model, fallback=self.fallback, at_construction=construction)

    def released(self):
        self.owner.release(self.identity)
        for provider in self.providers:
            self.owner.observe(provider)
