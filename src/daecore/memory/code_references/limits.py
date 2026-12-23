"""How much of a code reference check one step may read or write, and how often a check runs."""
from __future__ import annotations

# How often the daemon checks every workspace for the names memories mention.
NAME_SCAN_INTERVAL = 3600.0
# One transaction's share of a round, in rows written. Every writer in the
# installation waits on the store lease, so a round stays short enough that a
# waiting write never gives up, however many workspaces saw a name or names one
# record holds.
ROUND_BATCH_ROWS = 1024
# The most files of one project that the publishing transaction changes in its stored listing. A larger change
# writes a whole new listing in batches first.
LISTING_CHANGE_FILES = 8 * ROUND_BATCH_ROWS
# Maximum names whose predecessor or staged evidence is decoded at once.
ROUND_READ_NAMES = 256
# Rereading a record to confirm it still says what the round saw costs about
# this many rows, which is most of a batch of short memories.
ROUND_RECORD_ROWS = 16
# Longer than a waiting writer's lease poll, so it finds the lease free.
ROUND_BATCH_PAUSE_SECONDS = 0.06


__all__ = ['LISTING_CHANGE_FILES', 'NAME_SCAN_INTERVAL', 'ROUND_BATCH_PAUSE_SECONDS', 'ROUND_BATCH_ROWS',
           'ROUND_READ_NAMES', 'ROUND_RECORD_ROWS']
