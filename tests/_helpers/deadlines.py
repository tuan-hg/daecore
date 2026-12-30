"""Future waits for tests whose request clock advances explicitly."""
from concurrent.futures import wait
from types import SimpleNamespace


def use_call_clock(monkeypatch, read):
    """Replace the clock of a whole tool call. Its guard, worker and deadline must read one time, or it ends for one of them alone."""
    from daecore import request_deadline
    from daecore.server import tool_runtime, tool_worker

    clock = SimpleNamespace(perf_counter=read)
    for module in (tool_runtime, tool_worker, request_deadline):
        monkeypatch.setattr(module, 'time', clock)


def use_read_clock(monkeypatch, clock):
    """Inject time into real read budgets, including ones created by tool workers."""
    from daecore import request_deadline
    from daecore.relay_support import protocol

    # The ordinary test harness grants tool workers an hour. These clock
    # tests deliberately exercise the production allowance without waiting.
    monkeypatch.setattr(protocol, 'TOOL_TIMEOUT_SEC', 30.0)
    constructor = request_deadline.ReadBudget
    monkeypatch.setattr(request_deadline, 'ReadBudget', lambda **_kwargs: constructor(clock=clock))


def wait_with_clock(futures, *, clock, timeout):
    result = wait(futures, timeout=timeout)
    if not result.done:
        # A completed timeout spends the same interval on the simulated
        # request clock. Merely waking early must not manufacture expiry.
        clock[0] += timeout
    return result
