"""Best-effort lifecycle events for installation maintenance."""

from __future__ import annotations

import time
from contextlib import contextmanager, nullcontext
from typing import Any

from daecore.stage_timings import CHECKPOINT_STAGES, CallTimings, bind_timings


def emit_maintenance_event(kind: str, level: str = "info", **fields: Any) -> None:
    try:
        from daecore.observability.event_log import append_daemon_event

        append_daemon_event(kind, level, **fields)
    except Exception:  # noqa: BLE001 - maintenance events are best-effort telemetry
        pass


@contextmanager
def measure_update_phases(phase: str, *, update_id: str | None = None, record: dict | None = None):
    """Time consecutive phases without assigning their durable outcomes.

    The update receipt and maintenance manifest remain authoritative. Each
    completed interval, including one interrupted by an error, is a
    content-free observation in the daemon event stream and, with ``record``,
    an entry there that a committed update keeps in its receipt.
    """
    started = time.perf_counter()

    def advance(next_phase: str | None) -> None:
        nonlocal phase, started
        now = time.perf_counter()
        if phase is not None:
            duration_ms = max(0.0, (now - started) * 1000)
            if record is not None:
                record[phase] = duration_ms
            emit_maintenance_event(
                'update.phase_duration', phase=phase, duration_ms=duration_ms,
                **({'update_id': update_id} if update_id is not None else {}),
            )
        phase, started = next_phase, now

    try:
        yield advance
    finally:
        advance(None)


@contextmanager
def measure_update_step(step: str, *, update_id: str):
    """Time one step inside an update phase, to show where update time goes.
    Steps never feed the retry estimate, which counts whole phases only."""
    started = time.perf_counter()
    details = CallTimings(started, CHECKPOINT_STAGES) if step == 'checkpoint' else None
    try:
        with bind_timings(details) if details else nullcontext():
            yield
    finally:
        ended = time.perf_counter()
        emit_maintenance_event(
            'update.step_duration', step=step,
            duration_ms=max(0.0, (ended - started) * 1000), update_id=update_id,
        )
        if details:
            # These exclusive parts sum to the checkpoint, including on failure.
            for field, duration in details.snapshot(ended).items():
                emit_maintenance_event(
                    'update.step_duration', step=f"checkpoint_{field.removesuffix('_ms')}",
                    duration_ms=duration, update_id=update_id,
                )


def measured_update_retry_seconds(events, result, *, elapsed_sec: float = 0.0) -> int | None:
    """Estimate remaining update time from one successful local measurement.

    The caller reads a verified local receipt, whose recorded phase timings
    arrive as these rows. Timings include failed intervals, so rows alone never
    establish a successful sample. Missing, duplicated, unknown or invalid phase evidence
    means no estimate, not a fixed fallback. Recovery follows a different phase
    sequence and cannot supply this ordinary-update estimate.

    Candidate construction precedes the window. The five measured intervals
    omit verification and cleanup between reopen and the separate restart
    timer. Boot's independent warm-up timer is not added: it can overlap restart
    and has no update id. This approximate retry hint is never a lease or a
    completion promise; a retry can still encounter maintenance or warm-up.
    """
    import math

    phases = {
        'fence_entry', 'fence_to_checkpoint_manifest', 'manifest_to_cutover',
        'cutover_to_reopen', 'restart',
    }
    if (not isinstance(result, dict) or result.get('status') != 'committed'
            or result.get('daemon_restarted') is not True
            or not isinstance(result.get('id'), str) or not result['id']):
        return None
    durations = {}
    for row in events:
        if (not isinstance(row, dict) or row.get('kind') != 'update.phase_duration'
                or row.get('update_id') != result['id']):
            continue
        phase = row.get('phase')
        if not isinstance(phase, str) or phase not in phases:
            return None
        if phase in durations:
            return None
        value = row.get('duration_ms')
        if type(value) not in (int, float) or value < 0:
            return None
        try:
            value = float(value)
        except OverflowError:
            return None
        if not math.isfinite(value):
            return None
        durations[phase] = value
    if durations.keys() != phases or type(elapsed_sec) not in (int, float) or elapsed_sec < 0:
        return None
    try:
        total = math.fsum(durations.values()) / 1000
        elapsed = float(elapsed_sec)
    except OverflowError:
        return None
    if not math.isfinite(elapsed) or total <= 0:
        return None
    return max(1, math.ceil(total - elapsed))


__all__ = [
    "emit_maintenance_event", "measure_update_phases", "measure_update_step", "measured_update_retry_seconds",
]
