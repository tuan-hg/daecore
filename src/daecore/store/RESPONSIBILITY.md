# `daecore/store/`

This package implements the **derived-index projection worker** for generated
memory. Canonical writes commit synchronously to the memory store; the worker
applies the encrypted store's reference-only outbox to the retrieval index.

## Not to be confused with

- `daecore/storage/` — the SQLite-backed corpus index and encryption-aware
  connection/generation primitives.
- `daecore/memory/` — the canonical generated-memory store and lifecycle
  engine. Encrypted homes keep records and the projection outbox together in
  `store.enc`.

SQLite/SQLCipher journal files are database implementation details, not an
application acknowledgement layer.

## What lives here

- `outbox.py` — `OutboxDrainer`. It reads pending record references from the
  canonical encrypted store, projects the current record state (or deletion)
  into the derived index, and removes an obligation only after projection
  succeeds. Failures increment retry state without moving content elsewhere.

## Why a separate buffer

Agent writes acknowledge only after the canonical transaction commits with
`synchronous=FULL`. Read-your-writes behavior loads pending record ids from the
outbox and reads their bodies from the canonical store; the outbox itself never
duplicates content.

Canonical checkpoints include `store.enc`, so records and pending projection
obligations are captured atomically. Restore rebuilds the derived index before
reopening. Portable replacement likewise requires full index reconciliation.
