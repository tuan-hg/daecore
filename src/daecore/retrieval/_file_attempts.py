"""Decide when to retry one failed input and which earlier verdict still applies."""
from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timedelta

from daecore.storage.index.file_ledger import LedgerFile

# A watched edit gets one immediate retry for these transient failures.
MOMENT_CAUSES = frozenset({
    'time_limit', 'memory_limit', 'input_changed', 'input_unreadable',
    'decoder_crash', 'decoder_reply', 'decoder_start', 'decoder_failure',
})
EMBEDDING_INPUT = 'embedding_input'
# Crashes of fresh decoders on the same bytes under the same reader that leave a file out.
CRASHES_TO_LEAVE_OUT = 2
# A file that keeps failing is read again after waits that double from one sweep interval up to a day.
FIRST_RETRY = timedelta(minutes=15)
LONGEST_RETRY = timedelta(days=1)


def is_moment(cause: str | None) -> bool:
    """Whether a cause belongs to the moment rather than to the file."""
    return cause is not None and (cause in MOMENT_CAUSES or cause == EMBEDDING_INPUT or cause.startswith('unknown:'))


def retry_wait(count: int) -> timedelta:
    """The wait before the next read of a file whose last ``count`` attempts failed."""
    # The exponent is bounded so the product stays a valid time after any number of failures.
    return min(FIRST_RETRY * 2 ** min(count - 1, 16), LONGEST_RETRY)


def crash_count(row, fingerprint, reader, crashed):
    # Only fresh crashes on the same bytes and reader contribute to a refusal.
    previous = 0
    if row.attempt_cause is not None and (row.attempt_fingerprint, row.attempt_reader) == (fingerprint, reader):
        previous = row.attempt_crashes or 0
    return previous + int(crashed)


def attempt_wait(row, count, watched_edit, cause):
    if row.attempt_cause is None:
        if watched_edit and cause in MOMENT_CAUSES:
            return timedelta(0)
    elif row.attempted_at and row.next_attempt_at:
        # A quick retry leaves the subsequent backoff one step behind, even after a restart.
        quick_series = timedelta(0) if count == 2 else retry_wait(count - 2)
        if datetime.fromisoformat(row.next_attempt_at) - datetime.fromisoformat(row.attempted_at) == quick_series:
            return retry_wait(count - 1)
    return retry_wait(count)


def current_verdict(row):
    if row.verdict != 'left_out':
        return row
    if _verdict_stamp(row) == _observed_stamp(row) and row.latest_fingerprint == row.verdict_fingerprint:
        return row
    return replace(row, verdict=None, reason=None, detail=None, verdict_fingerprint=None,
                   verdict_reader=None, verdict_size=None, verdict_mtime_ns=None, verdict_identity=None,
                   verdict_at=None, recheck=False)


def _verdict_stamp(row: LedgerFile) -> tuple:
    return row.verdict_size, row.verdict_mtime_ns, row.verdict_identity


def _observed_stamp(row: LedgerFile) -> tuple:
    return row.observed_size, row.observed_mtime_ns, row.observed_identity
