"""A completed dependency does not renew the waiting request's deadline."""
import asyncio
from concurrent.futures import Future
from types import SimpleNamespace

import pytest

from daecore import request_deadline as deadlines


@pytest.mark.parametrize('asynchronous', [False, True])
def test_completion_after_expiry_never_returns_a_dependency_result(monkeypatch, asynchronous):
    clock = [0.0]
    monkeypatch.setattr(deadlines, 'time', SimpleNamespace(perf_counter=lambda: clock[0]))
    deadline = deadlines.RequestDeadline(0.0, 1.0)
    result = Future()
    result.set_result('the dependency completed')
    if asynchronous:
        wait = asyncio.wait

        async def completed(*args, **kwargs):
            ready = await wait(*args, **kwargs)
            clock[0] = 2.0
            return ready

        monkeypatch.setattr(asyncio, 'wait', completed)
        with pytest.raises(deadlines.RequestDeadlineExceeded):
            asyncio.run(deadline.wait_future_async(result))
    else:
        wait = deadlines.wait

        def completed(*args, **kwargs):
            ready = wait(*args, **kwargs)
            clock[0] = 2.0
            return ready

        monkeypatch.setattr(deadlines, 'wait', completed)
        with pytest.raises(deadlines.RequestDeadlineExceeded):
            deadline.wait_future(result)
    assert result.result() == 'the dependency completed', 'one waiter cannot cancel its peers'
