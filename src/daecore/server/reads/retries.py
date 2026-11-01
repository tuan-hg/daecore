"""Restart eligible read conflicts within the original caller's budget."""
from __future__ import annotations

import time

from daecore.request_deadline import current_deadline


def retry_read(read, *, retryable, retry=True, may_retry=None):
    """Each attempt must release its leases before returning or raising.

    The caller identifies data conflicts and retains its own access checks
    and work limits. A direct read without a deadline makes one attempt.
    """
    request = current_deadline()
    while True:
        if request is not None:
            request.check()
        try:
            result = read()
            if request is not None:
                request.check()
            return result
        except Exception as exc:  # noqa: BLE001 - retry only caller-identified data changes
            if not retryable(exc):
                raise
            if request is not None:
                request.check()
            if not retry or request is None or (may_retry is not None and not may_retry()):
                raise
            time.sleep(request.wait_seconds(0.01))
            request.check()
            if may_retry is not None and not may_retry():
                raise
