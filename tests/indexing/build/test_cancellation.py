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
