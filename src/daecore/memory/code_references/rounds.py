"""What one check starts from, checks and reports."""
from __future__ import annotations

from dataclasses import dataclass, field
from operator import itemgetter
from typing import NamedTuple

from daecore.memory.code_references import limits
from daecore.memory.code_references.check_record import UncheckedReason
from daecore.memory.code_references.listings import AliasListing
from daecore.memory.code_references.targets import NameTarget


@dataclass(frozen=True, slots=True)
class RoundProject:
    """One project enabled when a round began: the scan the round checked there, or why it could not check it."""

    workspace_id: str
    scan_id: str | None = None
    boot_id: str | None = None
    started_at: float | None = None
    finished_at: float | None = None
    coverage_hash: str | None = None
    unchecked: UncheckedReason | None = None
    detail: str | None = None  # for a scan that ended incomplete, the error's name
    # Each file the scan listed, by its logical path under the root and its physical path, for named_file.
    listing: AliasListing | None = None
    root: str | None = None  # the root the scan listed those logical paths under


@dataclass(frozen=True, slots=True)
class NameCapture:
    """What a round starts from, read in one store snapshot.

    ``predecessor`` is the published round, None before the first
    publication; ``assertions`` maps each current assertion of a
    tracked memory, one with no names included, to the release its results
    must follow; ``targets`` holds their names; ``witnesses`` the predecessor's
    Git witnesses used to recognize moves. Full histories are read in batches
    from that same predecessor while its publication and removal revisions hold.
    ``floors`` holds each project's
    latest check finish on the predecessor's rows; ``carried`` the date of the
    result each project had in the predecessor; ``listings`` each project's
    file listing in the predecessor, as its alias map and root.
    """

    predecessor: int | None
    # How many times names have left the store, when captured: a round staged across a change publishes nothing.
    removals: int
    assertions: dict[tuple[str, str], str | None]
    targets: tuple[NameTarget, ...]
    witnesses: dict[tuple[str, str, str, str], str] = field(default_factory=dict)
    floors: dict[str, float] = field(default_factory=dict)
    carried: dict[str, float] = field(default_factory=dict)
    listings: dict[str, tuple[str, str | None]] = field(default_factory=dict)


class RoundFence(NamedTuple):
    """What must still hold for a round to write: ``predecessor`` is still published, and names have left the
    store no more than ``removals`` times, both as the round captured them."""

    round_id: int
    predecessor: int | None
    removals: int


@dataclass(frozen=True, slots=True)
class RoundReport:
    """How a round ended at the store: whether it published, its counts by checked project (``TALLY_KEYS``),
    and, when what it staged did not match the names it set out to check, how many were missing and unexpected.
    Neither published nor miscounted, it must run again."""

    published: bool
    counts: dict[str, dict[str, int]] = field(default_factory=dict)
    missing: int = 0
    unexpected: int = 0
    # Per enabled project, the names a file being written blocked through ``UNSTABLE_LIMIT`` published checks in a
    # row, the project's unchecked or not.
    stuck: dict[str, int] = field(default_factory=dict)


def round_batches(entries):
    """Pack (record id, row cost, entry) in capture order, keeping a record whole whenever it fits."""
    from itertools import groupby

    def units():
        for _, record in groupby(entries, key=itemgetter(0)):
            pending = []
            total = limits.ROUND_RECORD_ROWS
            for _, cost, entry in record:
                pending.append((cost, entry))
                total += cost
                if total > limits.ROUND_BATCH_ROWS:
                    # The record cannot fit even an empty transaction. Emit its remaining names as they arrive.
                    for size, item in pending:
                        yield (item,), size
                    for _, size, item in record:
                        yield (item,), size
                    break
            else:
                yield [item for _, item in pending], total

    batch, rows = [], 0
    for names, cost in units():
        if batch and rows + cost > limits.ROUND_BATCH_ROWS:
            yield batch
            batch, rows = [], 0
        batch.extend(names)
        rows += cost
    if batch:
        yield batch


__all__ = ['NameCapture', 'RoundProject', 'RoundReport', 'round_batches']
