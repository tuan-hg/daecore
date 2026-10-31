"""Future waits for tests whose request clock advances explicitly."""
from concurrent.futures import wait


def wait_with_clock(futures, *, clock, timeout):
    result = wait(futures, timeout=timeout)
    if not result.done:
        # A completed timeout spends the same interval on the simulated
        # request clock. Merely waking early must not manufacture expiry.
        clock[0] += timeout
    return result
