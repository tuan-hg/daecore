from __future__ import annotations

import signal
import threading

import pytest

from daecore.retrieval.build.cancellation import defer_first_sigint
from daecore.retrieval.build.vectors import BuildCancelled


def test_first_sigint_requests_a_boundary_cancel_and_second_forces_interrupt(
    monkeypatch,
) -> None:
    installed = []
    previous = signal.default_int_handler

    monkeypatch.setattr(signal, "getsignal", lambda _signum: previous)
    monkeypatch.setattr(
        signal,
        "signal",
        lambda signum, handler: installed.append((signum, handler)),
    )

    # The production shape: the caller observes the request at its next batch
    # boundary and leaves the window by raising BuildCancelled.
    with pytest.raises(BuildCancelled):
        with defer_first_sigint() as cancel_requested:
            handler = installed[-1][1]
            assert cancel_requested() is False
            handler(signal.SIGINT, None)
            assert cancel_requested() is True
            with pytest.raises(KeyboardInterrupt):
                handler(signal.SIGINT, None)
            raise BuildCancelled("observed at the batch boundary")

    assert installed[-1] == (signal.SIGINT, previous)


def test_unobserved_late_request_reraises_at_window_exit(monkeypatch) -> None:
    # A Ctrl-C landing after the loop's last cancellation check must not be
    # silently discarded — the build would run its next stage against the
    # operator's explicit interrupt.
    installed = []
    previous = signal.default_int_handler

    monkeypatch.setattr(signal, "getsignal", lambda _signum: previous)
    monkeypatch.setattr(
        signal,
        "signal",
        lambda signum, handler: installed.append((signum, handler)),
    )

    with pytest.raises(KeyboardInterrupt):
        with defer_first_sigint():
            handler = installed[-1][1]
            handler(signal.SIGINT, None)  # lands after the "last check"

    assert installed[-1] == (signal.SIGINT, previous)


def test_non_main_thread_gets_an_inert_predicate(monkeypatch) -> None:
    calls = []
    monkeypatch.setattr(
        signal, "signal", lambda *a: calls.append(a) or signal.default_int_handler,
    )
    seen: dict = {}

    def _run() -> None:
        with defer_first_sigint() as cancel_requested:
            seen["value"] = cancel_requested()

    worker = threading.Thread(target=_run)
    worker.start()
    worker.join(timeout=5.0)

    assert seen["value"] is False
    assert calls == []


def test_forbidden_handler_replacement_keeps_ordinary_interrupts(monkeypatch) -> None:
    monkeypatch.setattr(signal, "getsignal", lambda _signum: signal.default_int_handler)

    def _refuse(_signum, _handler):
        raise ValueError("signal only works in main thread of the main interpreter")

    monkeypatch.setattr(signal, "signal", _refuse)

    with defer_first_sigint() as cancel_requested:
        assert cancel_requested() is False


def test_operator_builds_do_not_observe_the_priority_fence() -> None:
    # Absorb / refresh / MCP-refresh builds must not be cancellable by another
    # operator's fence: they serialize honestly on the generation lease.
    # Opting out returns the SIGINT predicate untouched, so no fence probe
    # ever runs on their per-file hot path either.
    from daecore.retrieval.build import pipeline

    def _sigint() -> bool:
        return False

    assert pipeline._compose_preemption(
        _sigint, yield_to_manual_priority=False,
    ) is _sigint


def test_preemptible_build_probes_the_fence_at_a_bounded_rate(monkeypatch) -> None:
    # The predicate is consulted roughly per source file; the probe behind it
    # is a file read. Rate-limited, a 10k-file build costs a handful of reads
    # instead of tens of thousands.
    from daecore.retrieval.build import pipeline

    probes: list[bool] = []
    monkeypatch.setattr(
        pipeline, "manual_build_priority_requested_by_other",
        lambda: probes.append(True) or False,
    )
    clock = {"now": 100.0}
    monkeypatch.setattr(pipeline.time, "monotonic", lambda: clock["now"])

    cancel = pipeline._compose_preemption(
        lambda: False, yield_to_manual_priority=True,
    )
    assert cancel() is False
    assert cancel() is False  # inside the interval: no second file probe
    assert len(probes) == 1
    clock["now"] += pipeline._PRIORITY_PROBE_INTERVAL_SEC
    assert cancel() is False
    assert len(probes) == 2


def test_observed_fence_latches_until_the_build_yields(monkeypatch) -> None:
    # A fence released a beat after being observed must not revive a build
    # the manual run already saw yielding: the observation is permanent for
    # this build, and no further probes run once it lands.
    from daecore.retrieval.build import pipeline

    answers = iter([True, False, False])
    probes: list[bool] = []
    monkeypatch.setattr(
        pipeline, "manual_build_priority_requested_by_other",
        lambda: probes.append(True) or next(answers),
    )
    clock = {"now": 100.0}
    monkeypatch.setattr(pipeline.time, "monotonic", lambda: clock["now"])

    cancel = pipeline._compose_preemption(
        lambda: False, yield_to_manual_priority=True,
    )
    assert cancel() is True
    clock["now"] += 10 * pipeline._PRIORITY_PROBE_INTERVAL_SEC
    assert cancel() is True
    assert len(probes) == 1
