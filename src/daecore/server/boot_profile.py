"""Bounded startup timing and state observations, independent of resource ownership."""
from __future__ import annotations

import contextlib
import time

from daecore import envconf
from daecore.observability import profile_io
from daecore.relay_support.diagnostics import stderr_note


def stage(stage: str, dt_ms: float, cpu_ms: float | None = None) -> None:
    """Emit one cold-start profile line.

    Format: ``daecore profile: <stage> <dt:.1f>ms``. Greppable for
    post-trace analysis. Stderr emission is gated on
    ``DAECORE_PROFILE_WARMUP=1``; the line is also appended to
    ``~/.daecore/profile.log`` unconditionally (``DAECORE_DISABLE_PROFILE_FILE=1``
    to opt out) so traces survive ``/mcp`` reconnect, where env vars set
    after Claude Code launch do not propagate to the respawned subprocess.
    """
    line = f"daecore profile: {stage} {dt_ms:.1f}ms"
    profile_io.profile_write(line)
    # The same stage also lands in daemon_events.jsonl as a content-free
    # boot-lane record, so cold-start telemetry survives without the
    # profile file and Doctor can read it beside the lifecycle events.
    try:
        import os as _os

        from daecore.observability.event_log import append_daemon_event

        append_daemon_event(
            'lifecycle.boot_stage', 'info',
            pid=_os.getpid(), stage=stage, duration_ms=round(dt_ms, 1),
            **({} if cpu_ms is None else {'cpu_ms': round(cpu_ms, 1)}),
        )
    except Exception:  # noqa: BLE001 - telemetry never blocks warmup
        pass
    if not envconf.get('DAECORE_PROFILE_WARMUP'):
        return
    stderr_note(line)


def process_start() -> None:
    """Record how long the process took to get here, which is the time that Python and the command line need to load."""
    import psutil

    with contextlib.suppress(psutil.Error):
        stage('process_start', max(0.0, time.time() - psutil.Process().create_time()) * 1000)


@contextlib.contextmanager
def timed(name: str):
    """Emit one ``stage`` for the block's wall time, also when the block raises.

    If the processor time of the whole process is much lower, the block waited, for example for the disk.
    """
    started, cpu_started = time.perf_counter(), time.process_time()
    try:
        yield
    finally:
        stage(name, (time.perf_counter() - started) * 1000, (time.process_time() - cpu_started) * 1000)


def state(**state: object) -> None:
    """Emit a one-line state dump for trace context (first_build, stale, skip).

    Same dual-sink shape as ``stage``. State affects which warmup branch ran;
    without it the per-stage numbers are ambiguous.
    """
    pairs = ' '.join(f'{k}={v}' for k, v in state.items())
    line = f"daecore profile: state {pairs}"
    profile_io.profile_write(line)
    if not envconf.get('DAECORE_PROFILE_WARMUP'):
        return
    stderr_note(line)


