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

_MIB = 1024 * 1024
_WINDOW_NS = 60 * 1_000_000_000
_MAX_PEAKS = 4096
_MAX_ESTIMATES = 128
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


def _unmeasured(peak):
    """Owners a peak sample charged as outside use; a two-field sample names none."""
    return peak[2] if len(peak) > 2 else ()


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
    """Bytes of the staged model artifact, including its external tensor files.

    Managed bundles own a directory. Count the selected graph and its other
    binary payloads; metadata/tokenizers and alternative ONNX graphs are not
    resident weights. No tensor is opened or model loaded for this estimate.
    """
    if path is None:
        return None
    path = Path(path)
    try:
        directory = path if file_probe.path_is_dir(path) else path.parent
        if not file_probe.path_exists(path):
            return None
        files = [p for p in file_probe.path_rglob(directory, '*') if file_probe.path_is_file(p)
                 and p.suffix.lower() not in {'.json', '.txt', '.md', '.lock'}
                 and (file_probe.path_is_dir(path) or p == path or p.suffix.lower() != '.onnx')]
        return sum(p.stat().st_size for p in files) if files else None
    except OSError:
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
        if str(envconf.get('DAECORE_RESIDENCY_PROBE')).strip().lower() == 'off':
            return None
        return self.probe(provider) if self.probe is not None else device_memory(provider, max_age_seconds=0)

    def _prune(self, state, now, identity):
        from daecore.lifecycle_gate import process_owner_alive

        alive = {tuple(identity): True}
        for key, device in list(state['devices'].items()):
            for owner, row in list(device['owners'].items()):
                person = tuple(row['identity'])
                if person not in alive:
                    alive[person] = process_owner_alive(person[0], person[1])
                if alive[person] is False:
                    del device['owners'][owner]
                elif alive[person] is None:
                    row['used'] = None
                elif (key.startswith('ram:') and person != tuple(identity)
                      and str(envconf.get('DAECORE_RESIDENCY_PROBE')).strip().lower() != 'off'):
                    try:
                        row['used'] = private_resident_bytes(person[0])
                    except (psutil.Error, AttributeError):
                        row['used'] = None
            if any(row[0] > now for row in device['peaks']):
                device['unknown_until'] = 0  # monotonic clock restarted with the host
            device['peaks'] = [row for row in device['peaks'] if now - _WINDOW_NS < row[0] <= now
                               and set(_unmeasured(row)).issubset(device['owners'])]
            if not device['owners'] and not device['peaks']:
                del state['devices'][key]
        for key, row in list(state['estimates'].items()):
            person = tuple(row['identity'])
            if person not in alive:
                alive[person] = process_owner_alive(person[0], person[1])
            if alive[person] is False:
                del state['estimates'][key]
        while len(state['estimates']) > _MAX_ESTIMATES:
            oldest = min(state['estimates'], key=lambda key: state['estimates'][key]['at'])
            del state['estimates'][oldest]

    def observe(self, provider, *, reading=_UNSET, model=None):
        with MODEL_SCHEDULER.hold(provider=provider, operation='memory observation'):
            if reading is _UNSET:
                reading = self.reading(provider)
            journal, identity = self._state()
            state, now = journal.read(), self.clock()
            self._prune(state, now, identity)
            result = self._observe(state, identity, provider, reading, now, model)
            journal.write(state)
            return result

    def _observe(self, state, identity, provider, reading, now, model):
        reserve = reserve_bytes(provider)
        if (not isinstance(reading, DeviceMemory) or reading.provider != provider
                or not isinstance(reading.adapter, str) or not reading.adapter
                or type(reading.total_bytes) is not int or reading.total_bytes <= 0
                or any(value is not None and (type(value) is not int or value < 0)
                       for value in (reading.device_used_bytes, reading.process_used_bytes, reading.process_budget_bytes))
                or reading.device_used_bytes is not None and reading.device_used_bytes > reading.total_bytes):
            for key, device in state['devices'].items():
                if key.startswith('ram:' if provider == CPU_PROVIDER else 'vram:'):
                    owner = device['owners'].get(f'{identity[0]}:{identity[1]}')
                    if owner is not None:
                        owner['used'] = None
            return Capacity(provider, None, None, None, None, 0, reserve, None, None, None, 'unknown', now)
        key = ('ram:' if provider == CPU_PROVIDER else 'vram:') + reading.adapter
        device = state['devices'].setdefault(key, {'owners': {}, 'peaks': [], 'unknown_until': 0})
        device['total'] = reading.total_bytes
        owner_key = f'{identity[0]}:{identity[1]}'
        owner = device['owners'].setdefault(owner_key, {'identity': identity, 'used': None, 'models': {}, 'observed': 0})
        if reading.observed_at_ns < owner['observed']:
            return Capacity(provider, reading.adapter, reading.total_bytes, None, None, 0, reserve,
                            None, None, None, 'stale-observation', reading.observed_at_ns)
        owner['used'] = reading.process_used_bytes
        owner['observed'] = reading.observed_at_ns
        own = sum(row['used'] or 0 for row in device['owners'].values())
        used = reading.device_used_bytes
        attribution = ('aggregate-conservative' if reading.process_used_bytes is None else
                       'partial-process-reports' if any(row['used'] is None for row in device['owners'].values())
                       else 'reported-processes')
        if used is not None:
            external = max(0, used - min(used, own))
            # Daecore processes this reading could not measure are charged as
            # outside use; macOS will not tell an ordinary account another
            # process's private memory. The sample names them so that it stops
            # counting once one exits, and replaces a smaller earlier sample only
            # if it cannot stop counting first.
            unmeasured = sorted(name for name, row in device['owners'].items() if row['used'] is None)
            peaks = device['peaks']
            while peaks and peaks[-1][1] <= external and set(unmeasured).issubset(_unmeasured(peaks[-1])):
                peaks.pop()
            peaks.append([now, external, unmeasured] if unmeasured else [now, external])
            if len(peaks) > _MAX_PEAKS:
                lost = peaks.pop(0)
                device['unknown_until'] = max(device['unknown_until'], lost[0] + _WINDOW_NS)
            peak = max((row[1] for row in peaks), default=external)
            limit = max(0, reading.total_bytes - max(external, peak) - reserve)
            available = max(0, limit - own)
            if now < device['unknown_until']:
                available = None
                attribution = 'history-incomplete'
        else:
            external = peak = limit = available = None
            attribution = 'process-budget-only' if reading.process_budget_bytes is not None else 'unknown'
        process_available = None
        if reading.process_budget_bytes is not None and reading.process_used_bytes is not None:
            process_available = max(0, reading.process_budget_bytes - reading.process_used_bytes - reserve)
            if available is not None:
                available = min(available, process_available)
        resident = owner['models'].get(model, {}).get('bytes', 0)
        return Capacity(provider, reading.adapter, reading.total_bytes, external, peak, own, reserve,
                        limit, available, process_available, attribution, reading.observed_at_ns,
                        resident, tuple(reading.sources))

    def publish(self, provider, before, after, *, session, model, fallback, at_construction=False):
        with MODEL_SCHEDULER.hold(provider=provider, operation='memory publication'):
            journal, identity = self._state()
            state, now = journal.read(), self.clock()
            self._prune(state, now, identity)
            result = self._observe(state, identity, provider, after, now, session)
            if result.adapter is not None and result.attribution != 'stale-observation':
                key = ('ram:' if provider == CPU_PROVIDER else 'vram:') + after.adapter
                owner = state['devices'][key]['owners'][f'{identity[0]}:{identity[1]}']
                prior = owner['models'].get(session, {})
                previous = prior.get('bytes', 0)
                measured = (isinstance(before, DeviceMemory) and before.provider == provider and before.adapter == after.adapter
                            and before.observed_at_ns <= after.observed_at_ns
                            and before.process_used_bytes is not None and after.process_used_bytes is not None)
                size = max(0, previous + after.process_used_bytes - before.process_used_bytes) if measured else fallback
                # Admission learns what building a session cost, when that was
                # measured; the batch planner then sizes each batch to the live
                # budget, so the peak later batches reach is not reserved.
                construction = (size if measured else None) if at_construction else prior.get('construction')
                owner['models'][session] = {'model': model, 'bytes': size or 0,
                                            'construction': construction, 'measured': measured}
                if construction is not None:
                    state['estimates'][key + ':' + provider + ':' + model + ':' + f'{identity[0]}:{identity[1]}'] = {
                        'bytes': construction, 'at': now, 'identity': identity}
            self._prune(state, now, identity)
            journal.write(state)
            return result

    def release(self, session):
        with MODEL_SCHEDULER.hold(operation='memory release', background_timeout=None):
            journal, identity = self._state()
            state = journal.read()
            self._prune(state, self.clock(), identity)
            for device in state['devices'].values():
                owner = device['owners'].get(f'{identity[0]}:{identity[1]}')
                if owner is not None:
                    owner['models'].pop(session, None)
            journal.write(state)

    def estimate(self, provider, artifact, *, adapter=None, fallback=None):
        """The largest learned cost of building this model's session on one device, else its staged size."""
        if artifact is None:
            return fallback
        staged = artifact_bytes(artifact)
        fallback = staged if staged is not None else fallback
        learned = self.learned_estimate(provider, artifact, adapter=adapter)
        return fallback if learned is None else learned

    def learned_estimate(self, provider, artifact, *, adapter):
        """The largest cost measured building this model's session on one device; None until one is."""
        if artifact is None or adapter is None:
            return None
        model = model_identity(artifact)
        with MODEL_SCHEDULER.hold(provider=provider, operation='memory estimate'):
            journal, identity = self._state()
            state = journal.read()
            self._prune(state, self.clock(), identity)
            prefix = ('ram:' if provider == CPU_PROVIDER else 'vram:') + adapter + ':' + provider + ':' + model + ':'
            readings = [row for key, row in state['estimates'].items() if key.startswith(prefix)]
            journal.write(state)
            return max(row['bytes'] for row in readings) if readings else None

    def record_admission(self, payload):
        with MODEL_SCHEDULER.hold(provider=payload['provider'], operation='admission telemetry'):
            journal, identity = self._state()
            return journal.record_admission(dict(payload, executor=identity))

    def admissions(self):
        """The last 128 admission receipts, retained even if a caller disappears."""
        with MODEL_SCHEDULER.hold(operation='admission diagnostics'):
            journal, _identity = self._state()
            return journal.admissions()

    def snapshot(self):
        with MODEL_SCHEDULER.hold(operation='memory diagnostics'):
            journal, identity = self._state()
            state = journal.read()
            self._prune(state, self.clock(), identity)
            journal.write(state)
            return state


def model_identity(path):
    path = Path(path)
    try:
        if not file_probe.path_exists(path):
            return hashlib.sha256(str(path.absolute()).encode()).hexdigest()
        directory = path if file_probe.path_is_dir(path) else path.parent
        files = ([path] if file_probe.path_is_file(path) else []) + sorted(
            p for p in file_probe.path_rglob(directory, '*') if file_probe.path_is_file(p) and p != path
            and p.suffix.lower() not in {'.json', '.txt', '.md', '.lock'}
            and (file_probe.path_is_dir(path) or p.suffix.lower() != '.onnx'))
        if not files:
            return hashlib.sha256(str(path.absolute()).encode()).hexdigest()
        identity = '|'.join(f'{p.resolve()}:{p.stat().st_size}:{p.stat().st_mtime_ns}' for p in files)
    except OSError:
        identity = str(path.absolute())
    return hashlib.sha256(identity.encode()).hexdigest()


MEMORY_BUDGET = MemoryBudget()


def recorded_gpu_use(identities) -> dict | None:
    """GPU memory these processes last recorded holding, read without the native lease.

    Every executor records its own reading after building a session and after
    each batch, so an idle worker's figure stays current; on Windows it is what
    DXGI says that process holds, and elsewhere it is unknown. ``identities``
    are ``(pid, process_start_mark)`` pairs. ``total_bytes`` is the adapter's capacity
    once one adapter has recorded it. None when none of them holds GPU memory.
    """
    from daecore.inference._memory_state import read_journal
    from daecore.lifecycle_gate import lifecycle_control_dir

    state = read_journal(lifecycle_control_dir()) or {'devices': {}}
    wanted = {tuple(identity) for identity in identities}
    used, totals = 0, set()
    for key, device in state['devices'].items():
        rows = [row for row in device['owners'].values() if tuple(row['identity']) in wanted]
        if key.startswith('vram:') and rows:
            totals.add(device.get('total'))
            for row in rows:
                used = None if used is None or row['used'] is None else used + row['used']
    if not totals:
        return None
    return {'used_bytes': used, 'total_bytes': totals.pop() if len(totals) == 1 else None}


class ModelMemory:
    """Allocation deltas and final admission at one session's executing boundary."""

    def __init__(self, provider, artifact, *, owner=MEMORY_BUDGET):
        self.provider, self.owner = provider, owner
        self.identity = uuid.uuid4().hex
        self.model = model_identity(artifact) if artifact is not None else self.identity
        self.artifact = Path(artifact) if artifact is not None else None
        self.fallback = artifact_bytes(artifact)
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
            size = self.owner.estimate(provider, self.artifact) if learned is None else learned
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
        with self._operation(before, primary, stage='construction', required=workspace_bytes if measured else None):
            yield primary

    def capacity(self):
        return self.owner.observe(self.provider, model=self.identity)

    @contextmanager
    def batch(self, plan, feeds):
        before = {provider: self.owner.reading(provider) for provider in self.providers}
        rows, tokens = 1, 1
        ids = feeds.get('input_ids') if isinstance(feeds, Mapping) else None
        if ids is not None and getattr(ids, 'ndim', None) == 2:
            rows, tokens = ids.shape
        self.pressure = False
        primary = None
        required = 0
        for provider, reading in before.items():
            capacity = self.owner.observe(provider, reading=reading, model=self.identity)
            required = plan.geometry.batch_bytes(rows, tokens) if plan is not None and provider == self.provider else 0
            self.pressure = self.pressure or capacity.pressure or capacity.available_bytes is not None and capacity.available_bytes < required
            if provider == self.provider and plan is not None:
                primary = capacity
                plan.observe_budget(capacity)
                plan.require_capacity(rows, tokens, capacity)
            else:
                if provider == self.provider:
                    primary = capacity
                capacity.admit(required, rows=rows)
        with self._operation(before, primary, stage='execution',
            required=plan.geometry.batch_bytes(rows, tokens) if plan else 0,
            rows=rows, tokens=tokens, arena=self.arena_limit_bytes):
            yield

    @contextmanager
    def _operation(self, before, capacity, *, stage, required, rows=None, tokens=None, arena=None):
        """Finish allocation accounting, then publish exactly one causal failure."""
        original = None
        try:
            yield
        except BaseException as exc:  # noqa: BLE001 - retain cancellation while cleanup runs
            original = exc
        failure = original
        if isinstance(original, Exception):
            failure = self._native_error(original, capacity, stage=stage, required=required,
                                         rows=rows, tokens=tokens, arena=arena)
        diagnostic = self._finish(before, failed=original is not None, construction=stage == 'construction')
        if diagnostic is not None:
            if original is None:
                failure = diagnostic
            elif isinstance(original, Exception) and isinstance(diagnostic, AcceleratorError) and diagnostic.worker_invalid:
                first = native_failure(failure, provider=self.provider, operation=stage)
                failure = diagnosed_failure(first, diagnostic)
        if failure is not None:
            if failure is original:
                raise failure
            raise failure from original

    def _native_error(self, exc, capacity, *, stage, required, rows=None, tokens=None, arena=None):
        if isinstance(exc, AcceleratorError) or classify_fault(exc) in {INPUT, QUEUE, NON_RETRYABLE}:
            return exc
        evidence = FailureEvidence(stage=stage, session_id=self.identity, model_identity=self.model,
                                   observed_at_ns=capacity.observed_at_ns if capacity else None,
                                   sources=FailureEvidence.bounded_sources(capacity.sources) if capacity else (),
                                   available_bytes=capacity.available_bytes if capacity else None,
                                   required_bytes=required, rows=rows, tokens=tokens, arena_limit_bytes=arena)
        fault = diagnose_allocation(native_failure(exc, provider=self.provider, operation=stage, evidence=evidence))
        if capacity is None or not capacity.known:
            record_failure(fault)
        return fault

    def _finish(self, before, *, failed, construction=False):
        diagnostic = None
        try:
            for provider in self.providers:
                after = self.owner.reading(provider)
                if not construction or not failed:
                    self.owner.publish(provider, before[provider], after, session=self.identity,
                                       model=self.model, fallback=self.fallback, at_construction=construction)
                else:
                    self.owner.observe(provider, reading=after)
        except Exception as exc:  # noqa: BLE001 - retain the first native observation through cleanup
            diagnostic = exc
        if construction and failed:
            try:
                self.owner.release(self.identity)
            except Exception as exc:  # noqa: BLE001 - cleanup cannot replace confirmed fatal evidence
                if diagnostic is None or (isinstance(exc, AcceleratorError) and exc.worker_invalid
                                          and not (isinstance(diagnostic, AcceleratorError) and diagnostic.worker_invalid)):
                    diagnostic = exc
        return diagnostic

    def released(self):
        self.owner.release(self.identity)
        for provider in self.providers:
            self.owner.observe(provider)
