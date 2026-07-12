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
- **Forward migration:** the one-shot v2 normalization (older rows
  migrated through the current `MemoryRecord` reader/writer,
  current-version rows rewritten in canonical v2 form) has been applied
  and its CLI verb removed. Future versions are rejected instead of
  being passed through; the next format bump ships with its own
  migration path.

## `SCHEMA_VERSION` (SQLite)

- **Location:** `src/daecore/storage/__init__.py:SCHEMA_VERSION`
- **Governs:** SQLite chunk-table layout — column names, types,
  constraints on `chunks`, `chunks_fts`, `vec_chunks`, `chunk_edges`
- **Versioning convention:** a MAJOR/structural change (new table, new or
  dropped column) bumps the INTEGER (`12 -> 13`). A MINOR change that only
  renames or relabels within the same table shape bumps the DECIMAL, a
  single tenth at a time (`13 -> 13.1 -> 13.2`; the tenth step rolls to the
  next integer). The constant is a float, consumed as `str()` everywhere.
- **Bump when:** a column is added, removed, or renamed in any of those
  tables.
- **Migration path** — on a version mismatch the index moves forward by
  whichever is cheaper:
  - *In-place migration (decimal bumps).* When
    `storage/corpus_migrations.py` registers a path from the on-disk
    version to the current one, the existing index is rewritten in place
    (ALTER / UPDATE / index swap) with the embeddings preserved — no
    re-embed. Each step is transactional and advances the recorded
    `schema_version` atomically; a missing path raises rather than
    silently treating "cannot migrate" as "migrated".
  - *Destructive rebuild (structural bumps / no registered path).*
    `daecore.storage.init_schema` drops the changed tables and the next
    refresh re-embeds the corpus.
- **Operator path:** `daecore migrate-schema` applies the in-place
  migration when one exists (exit 0) or reports that a full `daecore
  refresh` rebuild is required (exit 3); `daecore update` calls it
  automatically and only re-embeds when no in-place path exists. `daecore
  doctor`'s `schema` check surfaces the drift either way.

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
