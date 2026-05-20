# `daecore/store/`

This package implements the **application-level write buffer** —
sometimes called "App-WAL" in code review and architecture discussions.

## Not to be confused with

- `daecore/storage/` — the SQLite-backed chunk index. SQLite's own WAL
  (write-ahead log) is enabled there via `PRAGMA journal_mode=WAL`.

The two surfaces sit at different layers: this package buffers writes
above the SQLite layer; SQLite's WAL is the on-disk durability
mechanism below `storage/`. Bugs in either are reported and reasoned
about independently.

## What lives here

- `write_queue.py` — `WriteQueue` class. Operations accumulate in
  memory until `flush()` is called or a threshold is hit; flush hands
  a batched write to `storage.insert_chunk`. Insert-only at fresh
  rowids; rotation guards against double-write.

## Why a separate buffer

Indexing a large corpus produces thousands of inserts. Batching them
through this queue lets the storage layer do one transaction per N
writes instead of N transactions, removing the SQLite per-statement
overhead on the cold-rebuild path. The queue also enforces the
"insert at fresh rowids only" contract so a stale `full_rebuild=False`
caller cannot poison the index by overwriting active rows.
