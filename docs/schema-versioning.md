# Schema versioning

Daecore has THREE independent version constants. Each governs a different
on-disk surface; bumps to one do NOT imply bumps to the others.

## `MEMORY_SCHEMA_VERSION`

- **Location:** `src/daecore/memory/schema.py:MEMORY_SCHEMA_VERSION`
- **Governs:** JSONL record format in `memory/records.jsonl`,
  `memory/events.jsonl`, `memory/edges.jsonl`
- **Bump when:** a field is renamed, removed, or its type changes in any
  of those record shapes
- **Reader:** `daecore.memory.jsonl_backend.JsonlBackend` refuses to read
  records of an unsupported version
- **Writer:** `daecore.memory.engine` stamps the current version on
  every record written
- **Forward migration:** `daecore migrate schema-v2 [--home DIR]`
  normalizes existing `memory/records.jsonl` rows through the current
  `MemoryRecord` reader/writer. Older rows are upgraded, current-version
  rows are rewritten in canonical v2 form, and future versions are
  rejected instead of being passed through.

## `SCHEMA_VERSION` (SQLite)

- **Location:** `src/daecore/storage/__init__.py:SCHEMA_VERSION`
- **Governs:** SQLite chunk-table layout — column names, types,
  constraints on `chunks`, `chunks_fts`, `vec_chunks`, `chunk_edges`
- **Bump when:** a column is added, removed, or renamed in any of those
  tables
- **Reader:** `daecore.storage.init_schema` rebuilds the index on
  mismatch; `daecore doctor` `schema` check surfaces the drift before
  the rebuild

## `PRAGMA user_version` (migrations)

- **Location:** applied via `daecore.storage.migrations` scripts; each
  migration carries its own integer
- **Governs:** auxiliary-table migrations (schedules, runtime caches,
  log sidecars) layered on top of the canonical chunk schema
- **Bump when:** a new migration script is added under
  `storage/migrations/`
- **Reader:** `daecore.storage.migrations.run_pending_migrations`

## Coordination rule

A schema change that touches MULTIPLE on-disk surfaces (e.g. adding a
column to `chunks` AND bumping the memory record format simultaneously)
MUST bump every affected constant in the same PR and ship migration
scripts that bring existing installs forward.

If only one surface is touched, only that constant moves. Each surface
has its own forward-migration path; cross-surface coupling is the
caller's job to keep coherent — there is no global "daecore on-disk
version".

## Doctor surface

`daecore doctor` runs three checks that map to these constants:

- `schema` — `SCHEMA_VERSION` vs the stored value in the SQLite meta table
- `setup-schema-version` — `MEMORY_SCHEMA_VERSION` vs the first record's
  declared version
- (`PRAGMA user_version` is verified inline by
  `run_pending_migrations`; no separate doctor row)

A failing `schema` row means a chunk-table layout drifted; a failing
`setup-schema-version` means the memory store is either older than the
current runtime and needs the matching forward migration, or newer than
this runtime and cannot be safely read by this package version.
