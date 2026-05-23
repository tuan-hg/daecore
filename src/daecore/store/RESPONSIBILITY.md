# `daecore/store/`

This package implements the **application-level write buffer** for generated
memory. It is separate from SQLite storage and exists so MCP `remember` writes
can return after a local fsync instead of waiting for downstream indexing or
JSONL compaction.

## Not to be confused with

- `daecore/storage/` — the SQLite-backed corpus index. SQLite's own WAL
  (write-ahead log) is enabled there via `PRAGMA journal_mode=WAL`.
- `daecore/memory/` — the generated-memory JSONL store
  (`records.jsonl`, `events.jsonl`, `edges.jsonl`) and lifecycle engine.

The App-WAL here sits above the generated-memory JSONL store. SQLite's WAL
sits below the corpus index. They have different durability contracts and
backup rules.

## What lives here

- `write_queue.py` — `WriteQueue` class. `write()` appends one JSONL line to
  `write_queue.wal.jsonl`, fsyncs it, inserts the record into an in-memory
  MemTable, and then returns to the caller. A background drainer persists the
  MemTable entries into `MemoryStore.remember()` and appends flushed IDs to
  `write_queue.wal.tombstone`.

## Why a separate buffer

Agent writes should be durable and fast. The App-WAL gives the MCP write path
an acknowledgement point that survives process crash, while the MemTable gives
read-your-own-writes behavior before the background drainer has materialized the
record into `records.jsonl`.

Full backups must include this App-WAL and tombstone pair. A record can be
acknowledged to the agent after the App-WAL fsync but before it appears in the
generated-memory JSONL store.

Forced portable imports deliberately clear this App-WAL and tombstone pair after
replacing generated-memory records. Otherwise old acknowledged-but-undrained
writes could replay into the imported store on the next daemon start.
